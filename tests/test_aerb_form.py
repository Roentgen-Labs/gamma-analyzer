"""The FFF result as in the AERB guideline: Figures 1 and 2 and Table 1 (aerb_form.py)."""

import re

import numpy as np
import pytest
from synthetic import cut, fff_model, flat_model, profile_scan

from gamma_analyzer import aerb_form, analyze_profile, compare
from gamma_analyzer.compare import ComparisonOptions
from gamma_analyzer.plots import DARK
from gamma_analyzer.report import analysis_report, comparison_report

BASE = profile_scan(fff_model(), step=1.0)
WIDER = profile_scan(fff_model(e=101.5), step=1.0)


def texts(fig) -> str:
    return " | ".join(t.get_text() for ax in fig.axes for t in ax.texts)


def draw(function, a, baseline=None):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(4, 3))
    function(fig, (0.0, 0.0, 101.6, 76.2), a, baseline)
    return texts(fig)


@pytest.mark.parametrize("size", [(4.0, 3.0), (4.13, 3.23)])  # about as in the report and in the app
def test_no_label_cuts_an_axis_number_in_figure_2(size):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=size)
    aerb_form.draw_figure2(fig, (0.0, 0.0, 25.4 * size[0], 25.4 * size[1]), analyze_profile(BASE))
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    inside = [t for t in fig.axes[0].texts if t.get_text().strip()]
    numbers = [t for t in inside if re.fullmatch(r"\d+ ", t.get_text())]
    labels = [t for t in inside if "X_" in t.get_text()]
    assert {int(t.get_text()) for t in numbers} == {10, 20, 30, 40, 60, 90, 100, 110, 120} and len(labels) == 3
    boxes = [t.get_bbox_patch().get_window_extent() for t in labels]
    assert not any(b.overlaps(n.get_window_extent()) for b in boxes for n in numbers)


@pytest.mark.parametrize("side", [-1, 1])
def test_the_inflection_point_is_halfway_up_the_steep_region(side):
    """AERB: IP lies at h/2 between S and E."""
    a = analyze_profile(BASE)
    (xs, ys), (xe, ye) = aerb_form.steep_region(a, side)
    ip, rdv = a.get("ip_left" if side < 0 else "ip_right"), a.get("rdv_left" if side < 0 else "rdv_right")
    assert abs(xs) < abs(ip) < abs(xe) and ys > rdv > ye
    assert (ys + ye) / 2 == pytest.approx(rdv, abs=3.0)


def test_table1_holds_the_analysis_values():
    a = analyze_profile(BASE)
    (row,) = aerb_form.table1(a).rows
    main = [c.main for c in row]
    assert main[0] == "20 x 20" and [main[i] for i in (5, 7, 9)] == ["\u00b1 2 mm*", "\u00b1 2 %*", "\u00b1 2 mm*"]
    for i, key in enumerate(("ip_separation", "x90_width", "x75_width", "x60_width"), 1):
        assert float(main[i]) == pytest.approx(a.get(key) / 10.0, abs=0.0051)  # cm
    left, right = map(float, re.findall(r"[0-9.]+", row[2].sub))
    assert left + right == pytest.approx(a.get("x90_width") / 10.0, abs=0.011)
    assert float(main[6].split()[0]) == pytest.approx(a.get("symmetry"), abs=0.0051)
    assert main[8] == f"L {a.get('penumbra_left'):.1f}  R {a.get('penumbra_right'):.1f}"


def test_table1_of_a_comparison_marks_what_fails():
    c = compare(BASE, WIDER)
    baseline, measured = aerb_form.comparison_table1(c).rows
    assert baseline[0].sub.startswith("baseline") and measured[0].sub.startswith("measured")
    assert not any(cell.failed for cell in baseline)
    failed = {r.key for r in c.failures}
    assert measured[1].failed and "ip_separation" in failed
    assert measured[4].failed is any(k.startswith("x60") for k in failed)
    assert not measured[6].failed and not measured[8].failed


def test_table1_shows_the_tolerance_that_was_applied():
    options = ComparisonOptions()
    options.tolerances = options.tolerances.with_override("profile:fff", "ip_separation", 3.5)
    cell = aerb_form.comparison_table1(compare(BASE, WIDER, options)).rows[1][5]
    assert cell.main == "\u00b1 3.5 mm* / \u00b1 2 mm*"


def test_html_has_the_columns_of_the_guideline():
    html = aerb_form.table1_html(aerb_form.comparison_table1(compare(BASE, WIDER)))
    head = html[:html.index("</thead>")]
    assert head.count("<th ") == 12 and head.count("colspan=2") == 2 and head.count("Tolerance") == 3
    assert all(s in head for s in ("Collimator set field size", "X<sub>90&nbsp;%</sub> (cm)", "Symmetry", "Penumbra (mm)"))
    assert html[html.index("<tbody>"):].count("<td") == 20 and "\u2717" in html and aerb_form.FOOTNOTE in html


def test_figures_carry_the_labels_of_the_guideline():
    a = analyze_profile(BASE)
    one, two = draw(aerb_form.draw_figure1, a), draw(aerb_form.draw_figure2, a, analyze_profile(WIDER))
    for label in ("IP_L", "IP_R", "P_a", "P_b", "1.6 \u00d7 RDV", "0.4 \u00d7 RDV", "h", "S", "E"):
        assert label in one
    assert all(f"X_{{{n}}}" in two for n in (90, 75, 60)) and f"{a.get('x75_width') / 10:.2f} cm" in two
    assert aerb_form.figure_png(1, a, None, DARK, dpi=60).startswith(b"\x89PNG")


def test_a_scan_without_one_edge_is_drawn_and_says_so():
    a = analyze_profile(cut(BASE, hi=60.0))
    assert "right field edge" in draw(aerb_form.draw_figure1, a) and "not reached" in draw(aerb_form.draw_figure2, a)
    (row,) = aerb_form.table1(a).rows
    assert row[1].main == aerb_form.NONE and row[8].main.endswith("R " + aerb_form.NONE)


def test_the_form_is_in_every_fff_report_and_in_no_other(monkeypatch):
    calls = []
    monkeypatch.setattr(aerb_form, "draw_figures", lambda fig, box, a, b, t: calls.append(b is not None))
    flat = profile_scan(flat_model(), step=1.0, fff=False)
    small = profile_scan(fff_model(e=20.0, k2=0.0), step=1.0, field=40.0)
    assert analyze_profile(small).beam == "fff-small"
    comparison_report([compare(BASE, WIDER), compare(flat, flat), compare(small, small)])
    assert calls == [True]
    analysis_report([analyze_profile(s) for s in (BASE, flat, small)])
    assert calls == [True, False]


def test_the_fingerprint_follows_the_data():
    a, b = analyze_profile(BASE), analyze_profile(WIDER)
    assert aerb_form.fingerprint(a, None) == aerb_form.fingerprint(analyze_profile(BASE), None)
    assert len({aerb_form.fingerprint(a, None), aerb_form.fingerprint(b, None), aerb_form.fingerprint(a, b)}) == 3
    assert np.isfinite(a.p).all()
