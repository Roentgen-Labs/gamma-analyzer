"""The web app (app.py), run headless with Streamlit's AppTest: the example gives the library's results, the settings
recompute them, and the PDF report and downloads are offered. File uploads cannot be simulated by AppTest; the
code behind the upload tables is tested in test_appdata.py."""

import sys
from pathlib import Path

import pytest
from synthetic import cut, write_mcc

pytest.importorskip("streamlit")
pytest.importorskip("matplotlib")

from streamlit.testing.v1 import AppTest  # noqa: E402

from gamma_analyzer import appdata, compare, pair_scans, read_file  # noqa: E402
from gamma_analyzer.compare import ComparisonOptions  # noqa: E402
from gamma_analyzer.gamma import GammaCriteria  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src" / "gamma_analyzer"
EXAMPLES = SRC / "examples"


def library_results(options: ComparisonOptions | None = None):
    pairs = pair_scans(read_file(EXAMPLES / "example_baseline.mcc").scans,
                       read_file(EXAMPLES / "example_measurement.mcc").scans)
    return [compare(p.reference, p.measured, options) for p in pairs if p.reference is not None]


@pytest.fixture
def app() -> AppTest:
    at = AppTest.from_file(str(SRC / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    return at


@pytest.fixture
def example(app) -> AppTest:
    app.toggle(key="example").set_value(True).run()
    assert not app.exception
    return app


def metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


def test_starts_with_instructions(app):
    assert any(m.value == "### Check and verify your linac beam data" for m in app.markdown)
    assert [t.label for t in app.tabs] == ["Results", "Scans and pairing", "Settings", "Report and downloads", "About"]
    assert not app.error and not app.metric
    assert any("once there are results" in i.value for i in app.info)


def test_example_gives_the_library_results(example):
    results = library_results()
    failed = [c for c in results if c.verdict == "fail"]
    assert [e.value for e in example.error] == [
        f"**FAIL**: {len(failed)} of {len(results)} comparisons outside tolerance; 1 scan not compared"]
    # AppTest of older Streamlit versions lists an expander with an icon as a status
    left_out = next(e for e in [*example.expander, *example.status] if "not compared" in e.label)
    assert left_out.label == f"**1 of {len(results) + 1} measured scans not compared**"
    assert "example_measurement.mcc#5" in left_out.markdown[0].value
    # the first failing comparison is shown first
    pick = example.selectbox(key="pick")
    assert pick.value == 0 and pick.options[0].endswith("(FAIL)")
    c = results[0]
    assert metric(example, "\u03b3 pass rate") == f"{c.gamma.pass_rate:.1f} %"
    assert metric(example, "Max \u03b3") == f"{c.gamma.maximum:.2f}"
    n_tol = sum(r.tolerance is not None and r.status in ("pass", "fail") for r in c.rows)
    assert metric(example, "Out of tolerance") == f"{len(c.failures)} of {n_tol}"


def test_a_scan_that_ends_in_the_field_is_not_a_pass(app, monkeypatch, tmp_path):
    """The example is replaced by a cross-plane profile and the same profile cut at +60 mm."""
    whole = read_file(EXAMPLES / "example_baseline.mcc").scans[1]
    ups = {"baseline": [whole], "measured": [cut(whole, hi=60.0)]}
    files = {k: write_mcc(tmp_path / f"{k}.mcc", v, "05-Jan-2026 08:30:00") for k, v in ups.items()}
    monkeypatch.setattr(appdata, "example_uploads",
                        lambda: {k: [appdata.Upload(p.name, p.read_bytes())] for k, p in files.items()})
    app.toggle(key="example").set_value(True).run()
    assert not app.exception and not app.error and not app.success
    texts = [w.value for w in app.warning]
    assert "**INCOMPLETE**: a parameter could not be evaluated" in texts
    assert any(t.startswith("Not everything could be evaluated: no value in the measurement for: ") for t in texts)
    assert app.selectbox(key="pick").options[0].endswith("(incomplete)")


def test_an_fff_profile_is_shown_in_the_aerb_form(example):
    assert any(m.value == "##### AERB Table 1" for m in example.markdown)
    assert any("Separation between IP<sub>L</sub>" in h.proto.body for h in example.get("html"))
    example.selectbox(key="pick").set_value(2).run()  # a depth dose
    assert not example.exception and not any(m.value == "##### AERB Table 1" for m in example.markdown)


def test_another_comparison_can_be_shown(example):
    results = library_results()
    example.selectbox(key="pick").set_value(2).run()
    assert not example.exception
    assert any(m.value == f"#### 3. {results[2].measured.describe()}" for m in example.markdown)
    assert metric(example, "\u03b3 pass rate") == f"{results[2].gamma.pass_rate:.1f} %"


def test_settings_recompute_the_results(example):
    example.radio(key="norm").set_value("local").run()
    local = library_results(ComparisonOptions(criteria=GammaCriteria(2.0, 2.0, True, 10.0)))
    failed = sum(c.verdict == "fail" for c in local)
    assert failed > 1  # the depth dose fails local gamma at depth
    assert example.error[0].value == f"**FAIL**: {failed} of {len(local)} comparisons outside tolerance; 1 scan not compared"

    example.radio(key="norm").set_value("global").run()
    example.number_input(key="dose").set_value(1.0).run()
    example.number_input(key="dta").set_value(1.0).run()
    strict = library_results(ComparisonOptions(criteria=GammaCriteria(1.0, 1.0, False, 10.0)))
    assert metric(example, "\u03b3 pass rate") == f"{strict[0].gamma.pass_rate:.1f} %"
    assert not example.exception


def test_the_beam_type_does_not_replace_what_the_files_state(example):
    """The example states its beam type: 'electron' for all scans that do not must not change a result."""
    before = [m.value for m in example.metric]
    example.selectbox(key="beam").set_value("electron").run()
    assert not example.exception and [m.value for m in example.metric] == before
    assert example.error[0].value.startswith("**FAIL**: ")


def test_pdf_report_and_downloads(example):
    create = next(b for b in example.button if b.label == "Create the PDF report")
    create.click().run()
    assert not example.exception
    signature, pdf, name = example.session_state["pdf"]
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    assert name.startswith("gamma_report_") and name.endswith(".pdf")
    labels = [d.proto.label for d in example.get("download_button")]
    assert labels == ["Download the PDF report", "Results (CSV)", "Results (JSON)", "Gamma curve of comparison 1 (CSV)"]

    # a change of the report details makes the PDF stale: it must be created again
    example.text_input(key="r_inst").input("Clinic").run()
    assert "Download the PDF report" not in [d.proto.label for d in example.get("download_button")]
    assert any("create the PDF again" in c.value for c in example.caption)


def test_browser_version_says_how_long_the_report_takes(monkeypatch):
    """There Python and the page share one thread: no spinner can be shown while the report is drawn."""
    monkeypatch.setattr(sys, "platform", "emscripten")
    at = AppTest.from_file(str(SRC / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception and not any("takes about" in c.value for c in at.caption)
    at.toggle(key="example").set_value(True).run()
    assert not at.exception and 0 < len(library_results()) <= 5
    assert any(c.value.startswith("In the browser this takes about 10 seconds.") for c in at.caption)


def test_example_can_be_switched_off(example):
    example.toggle(key="example").set_value(False).run()
    assert not example.exception and not example.error and not example.metric
