"""The data behind the web app (appdata.py): the set-up and tolerance editors, the pairing the user chooses, and
the result tables. Uses the synthetic example shipped with the app."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
from synthetic import cut

pd = pytest.importorskip("pandas")

from gamma_analyzer import compare, read_file  # noqa: E402
from gamma_analyzer.appdata import (  # noqa: E402
    SWAP_COL,
    TOL_COL,
    Item,
    PairChoice,
    analysis_summary_frame,
    apply_setup,
    example_uploads,
    fill_beam,
    fmt,
    fmtu,
    gamma_frame,
    limits_frame,
    limits_summary,
    parameter_frame,
    resolve_pairs,
    setup_frame,
    summary_frame,
    tolerance_frame,
    tolerance_set,
    values_frame,
)
from gamma_analyzer.compare import ComparisonOptions, check_limits  # noqa: E402
from gamma_analyzer.depthdose import analyze_depth_dose  # noqa: E402
from gamma_analyzer.model import Curve  # noqa: E402
from gamma_analyzer.profiles import analyze_profile  # noqa: E402
from gamma_analyzer.protocols.aerb import ToleranceSet  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "src" / "gamma_analyzer" / "examples"


def items(name: str, prefix: str) -> list[Item]:
    return [Item(f"{prefix}1.{s.index}", s, f"{name}:{s.index}") for s in read_file(EXAMPLES / name).scans]


@pytest.fixture(scope="module")
def baseline() -> list[Item]:
    return items("example_baseline.mcc", "b")


@pytest.fixture(scope="module")
def measured() -> list[Item]:
    return items("example_measurement.mcc", "m")


def test_example_uploads_are_the_shipped_files():
    ups = example_uploads()
    assert [u.name for u in ups["baseline"]] == ["example_baseline.mcc"]
    assert ups["measured"][0].data == (EXAMPLES / "example_measurement.mcc").read_bytes()
    assert len(ups["measured"][0].digest) == 16


def test_number_formats():
    assert fmt(None) == fmt(math.nan) == "\u2013"
    assert fmt(-0.001) == "0.00" and fmt(-0.001, signed=True) == "+0.00"
    assert fmtu(2.976, "mm", signed=True) == "+2.98" and fmtu(0.67891, "") == "0.679"
    assert fmtu(5.0, "%/mm") == "5.00" and fmtu(1.23456, "unknown unit") == "1.235"


# -- set-up editor -----------------------------------------------------------------------------------------------
def test_setup_editor_changes_only_what_was_edited(measured):
    it = measured[0]
    frame = setup_frame([("measured", it)])
    assert frame.loc[it.id, "Role"] == "measurement" and frame.loc[it.id, "Curve"] == "inplane"
    assert frame.loc[it.id, "Energy"] == 6.0 and frame.loc[it.id, "FFF"] == "yes"
    assert apply_setup(it, frame.loc[it.id], frame.loc[it.id].copy()) is it  # nothing changed

    edited = frame.loc[it.id].copy()
    edited["Energy"], edited["FFF"], edited["Curve"] = 10.0, "no", "crossplane"
    new = apply_setup(it, frame.loc[it.id], edited)
    assert new.scan.meta.energy == 10.0 and new.scan.meta.fff is False and new.scan.curve == Curve.CROSSPLANE
    assert new.fingerprint != it.fingerprint and new.id == it.id
    note = new.scan.warnings[-1]
    assert note.startswith("set in the app: ") and "energy 10.0 (file: 6.0)" in note and "fff no (file: yes)" in note
    assert it.scan.meta.energy == 6.0 and not any("set in the app" in w for w in it.scan.warnings)  # a copy

    cleared = frame.loc[it.id].copy()
    cleared["SSD (mm)"] = math.nan
    assert apply_setup(it, frame.loc[it.id], cleared).scan.meta.ssd_mm is None


def test_left_and_right_can_be_exchanged(measured):
    it, depth = measured[0], measured[2]
    frame = setup_frame([("measured", it), ("measured", depth)])
    assert not frame[SWAP_COL].any()
    edited = frame.copy()
    edited[SWAP_COL] = True
    new = apply_setup(it, frame.loc[it.id], edited.loc[it.id])
    assert new.scan.positions[0] == -it.scan.positions[-1] and new.scan.values[0] == it.scan.values[-1]
    assert new.scan.warnings[-1] == "set in the app: left and right exchanged" and new.fingerprint != it.fingerprint
    assert depth.scan.curve is Curve.PDD and apply_setup(depth, frame.loc[depth.id], edited.loc[depth.id]) is depth


def test_the_beam_type_is_filled_in_only_where_the_file_is_silent(measured):
    it = measured[0]  # its file states FFF
    assert fill_beam(it, "auto") is it and fill_beam(it, "flattened") is it and fill_beam(it, "electron") is it
    silent = Item(it.id, it.scan.with_meta(fff=None), "f")
    new = fill_beam(silent, "fff")
    assert new.scan.meta.fff is True and new.fingerprint != "f" and silent.scan.meta.fff is None
    assert new.scan.warnings[-1] == "set in the app: beam type FFF (file: not stated)"
    assert fill_beam(silent, "auto") is silent and fill_beam(silent, "electron") is silent  # the file states photons

    # a value entered for a single scan is kept
    frame = setup_frame([("measured", silent)])
    edited = frame.loc[silent.id].copy()
    edited["FFF"] = "no"
    assert fill_beam(apply_setup(silent, frame.loc[silent.id], edited), "fff").scan.meta.fff is False


# -- tolerance editor --------------------------------------------------------------------------------------------
def test_tolerance_editor_round_trip():
    original = tolerance_frame("relative")
    assert len(original) == sum(len(t) for t in ToleranceSet().by_kind.values())
    assert set(original["Unit"]) == {"mm", "% (relative)"}
    assert set(tolerance_frame("points")["Unit"]) == {"mm", "% (relative)", "% (points)"}  # "rel" stays relative

    ts, changes = tolerance_set(original, original.copy())
    assert changes == [] and ts.by_kind == ToleranceSet().by_kind

    edited = original.copy()
    ip = (edited["kind"] == "profile:fff") & (edited["key"] == "ip_separation")
    r50 = (edited["kind"] == "pdd:electron") & (edited["key"] == "r50")
    edited.loc[ip, TOL_COL] = 3.5
    edited.loc[r50, TOL_COL] = math.nan
    ts, changes = tolerance_set(original, edited)
    assert ts.for_kind("profile:fff")["ip_separation"].limit == 3.5
    assert "r50" not in ts.for_kind("pdd:electron") and "r100" in ts.for_kind("pdd:electron")
    assert ts.for_kind("profile:flattened") == ToleranceSet().for_kind("profile:flattened")
    assert changes == ts.changes() and len(changes) == 2
    assert changes[0].endswith("\u00b13.5 mm (was \u00b12 mm)") and changes[1].endswith("removed (was \u00b14 %)")


def test_summary_shows_all_three_verdicts(baseline, measured):
    scans = [measured[0].scan, measured[1].scan, cut(measured[1].scan, hi=60.0)]
    table = summary_frame([compare(baseline[min(i, 1)].scan, s) for i, s in enumerate(scans)])
    assert list(table["Result"]) == ["\u2717 FAIL", "\u2713 pass", "\u26a0 INCOMPLETE"]
    assert table["Findings"][2].startswith("no value in the measurement for: ") and table["Findings"][1] == "none"


def test_widened_tolerance_changes_the_parameter_verdict(baseline, measured):
    original = tolerance_frame("relative")
    edited = original.copy()
    for key in ("ip_separation", "x60_width"):
        edited.loc[(edited["kind"] == "profile:fff") & (edited["key"] == key), TOL_COL] = 3.0
    ts, _ = tolerance_set(original, edited)
    assert compare(baseline[0].scan, measured[0].scan).verdict == "fail"
    assert compare(baseline[0].scan, measured[0].scan, ComparisonOptions(tolerances=ts)).verdict == "pass"


# -- pairing -----------------------------------------------------------------------------------------------------
def test_automatic_pairing(baseline, measured):
    plan = resolve_pairs(baseline, measured)
    assert [(m.id, b.id, force) for m, b, force, _ in plan.pairs] == [
        ("m1.1", "b1.1", False), ("m1.2", "b1.2", False), ("m1.3", "b1.3", False), ("m1.4", "b1.4", False)]
    assert [p.measured.label for p in plan.unpaired] == ["example_measurement.mcc#5"]
    assert "no matching reference" in plan.unpaired[0].notes[0]
    assert len(plan.table) == 5 and plan.table[0][2].startswith("automatic")


def test_pairing_chosen_by_the_user(baseline, measured):
    choices = {"m1.1": PairChoice("b1.2"),  # cross-plane baseline for the in-plane scan: set-up differs
               "m1.2": PairChoice("none"),
               "m1.5": PairChoice("b1.1", force=True)}  # 10x10 scan against the 20x20 baseline, compared anyway
    plan = resolve_pairs(baseline, measured, choices)
    pairs = {m.id: (b.id, force, notes) for m, b, force, notes in plan.pairs}
    assert set(pairs) == {"m1.3", "m1.4", "m1.5"}
    assert pairs["m1.5"] == ("b1.1", True, ["baseline chosen by the user"])
    notes = {p.measured.label: p.notes[0] for p in plan.unpaired}
    assert notes["example_measurement.mcc#2"] == "not compared (no baseline chosen)"
    assert notes["example_measurement.mcc#1"].startswith("not compared with example_baseline.mcc#2: the set-up differs")
    table = {row[0]: row[2] for row in plan.table}
    assert "tick 'Compare anyway'" in table["example_measurement.mcc#1"]
    assert table["example_measurement.mcc#5"] == "chosen (set-up differs, compared anyway)"

    m, b, force, _ = next(p for p in plan.pairs if p[0].id == "m1.5")
    c = compare(b.scan, m.scan, force=force)
    assert c.overridden  # the report says that the pairing rule was overridden


# -- result tables -----------------------------------------------------------------------------------------------
def test_result_tables(baseline, measured):
    comparisons = [compare(b.scan, m.scan) for m, b, _, _ in resolve_pairs(baseline, measured).pairs]
    c = comparisons[0]
    checked = parameter_frame(c, True)
    assert list(checked.columns[:4]) == ["Parameter", "Result", "Deviation", "Tolerance"]
    ip = checked[checked["Parameter"].str.startswith("Separation of IPL and IPR")].iloc[0]
    assert (ip["Result"], ip["Deviation"], ip["Tolerance"]) == ("\u2717 FAIL", "+2.98 mm", "\u00b12 mm")
    other = parameter_frame(c, False)
    assert len(checked) + len(other) == len(c.rows) and "Difference" in other.columns

    g = gamma_frame(c)
    assert list(g["Criteria"]) == [c.gamma.criteria.label, *(x.criteria.label for x in c.extra_gamma)]
    assert list(g["Result"]) == ["\u2713 pass", "info", "info"]
    assert {f"{name.capitalize()} (%)" for name in c.gamma.regions} <= set(g.columns)

    s = summary_frame(comparisons)
    assert list(s["Result"]) == ["\u2717 FAIL", "\u2713 pass", "\u2713 pass", "\u2713 pass"]
    assert list(s["Findings"])[1:] == ["none"] * 3 and "Separation" in s["Findings"][0]


def test_analysis_tables(measured):
    analyses = [analyze_profile(it.scan) if it.scan.curve.is_profile else analyze_depth_dose(it.scan)
                for it in measured]
    frame = analysis_summary_frame(analyses)
    expected = ["none apply" if not check_limits(a) else "\u2713 all within" for a in analyses]
    assert list(frame["AERB limits"]) == expected and "\u2713 all within" in expected
    electron = analyses[3]
    checks = check_limits(electron)
    unknown = replace(checks[0], value=None, passed=None)
    assert limits_summary([*checks, unknown]) == "\u26a0 1 not measured"
    assert limits_summary([unknown, replace(checks[0], passed=False)]) == "\u2717 1 outside, 1 not measured"
    assert list(limits_frame([unknown])["Result"]) == ["\u26a0 not measured"]
    limits = limits_frame(checks)
    assert set(limits["Result"]) == {"\u2713 within"} and set(limits["Scan"]) == {"Measured"}
    values = values_frame(electron)
    assert "R50" in set(values["Parameter"]) or any(p.startswith("R50") for p in values["Parameter"])
    assert len(values) == len(electron.values)
