"""Streamlit web app: compare water-tank scans with their commissioning baseline.

Run with ``gamma-analyzer app`` or ``streamlit run src/gamma_analyzer/app.py``. In the browser version (stlite on
the project's GitHub Pages) Python runs inside the browser, so the files are not sent anywhere.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime

import pandas as pd
import streamlit as st

from gamma_analyzer import __version__, aerb_form
from gamma_analyzer.appdata import (
    LENGTH_COLS,
    ROLES,
    SWAP_COL,
    TOL_COL,
    Item,
    PairChoice,
    Upload,
    analysis_summary_frame,
    apply_setup,
    digest,
    example_uploads,
    fill_beam,
    fmt,
    gamma_frame,
    limits_frame,
    parameter_frame,
    resolve_pairs,
    scan_date,
    setup_frame,
    summary_frame,
    tolerance_frame,
    tolerance_set,
    values_frame,
)
from gamma_analyzer.charts import analysis_chart, analysis_table, comparison_chart, comparison_table
from gamma_analyzer.compare import Comparison, ComparisonOptions, NotComparable, Pairing, check_limits, compare
from gamma_analyzer.depthdose import DepthDoseAnalysis, DepthDoseOptions, analyze_depth_dose
from gamma_analyzer.export import (
    DISCLAIMER,
    analysis_csv,
    analysis_dict,
    comparison_csv,
    comparison_dict,
    document,
    gamma_curve_csv,
)
from gamma_analyzer.gamma import GammaCriteria
from gamma_analyzer.model import Curve, FileRead, Scan
from gamma_analyzer.plots import DARK, LIGHT, Theme
from gamma_analyzer.profiles import ProfileAnalysis, ProfileOptions, analyze_profile
from gamma_analyzer.readers import decode, read_text
from gamma_analyzer.report import EDGE_METHODS, overall_verdict
from gamma_analyzer.uploads import keep_upload_answers

keep_upload_answers()
st.set_page_config(page_title="Check and verify your linac beam data | Gamma analyzer", page_icon="\u2622", layout="wide")

REPO_URL = "https://github.com/Roentgen-Labs/gamma-analyzer"
FORMATS = ("Formats: PTW mcc, IBA RFA-300 ASCII, OmniPro-Accept text, w2CAD, Sun Nuclear text (snctxt), and plain "
           "text or CSV tables.")
IN_BROWSER = sys.platform == "emscripten"  # stlite / Pyodide
ON_THIS_COMPUTER = st.get_option("server.address") in ("127.0.0.1", "localhost")  # the Windows program, gamma-analyzer app


def drawing_time(n: int) -> str:
    """How long the PDF of ``n`` results takes in the browser (measured: 10 results 15 s, 40 results 46 s)."""
    return (f"In the browser this takes about {5 * math.ceil((n + 5) / 5)} seconds. The page does not react until the report "
            "is ready.")


def where_files_go() -> str:
    if IN_BROWSER:
        return "The app runs in your browser (Python on WebAssembly): the files are read on this computer and not uploaded."
    if ON_THIS_COMPUTER:
        return ("The app runs on your computer, and no other computer can open it: the files are read here and not uploaded. "
                "They are kept in memory until you close the program and not stored.")
    return "Files are read by the server that runs this app, kept in memory for the session and not stored."


# -- cached computations (keyed by file content and settings) --------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=64)
def read_upload(name: str, data: bytes, curve: str | None, unit: str | None) -> FileRead:
    return read_text(decode(data), source=name, curve=Curve(curve) if curve else None, position_unit=unit)


@st.cache_data(show_spinner=False, max_entries=1024)
def run_compare(key: str, _ref: Scan, _meas: Scan, _opts: ComparisonOptions, force: bool) -> Comparison | str:
    del key  # the cache key: fingerprints of both scans, the options and force
    try:
        return compare(_ref, _meas, _opts, force=force)
    except (NotComparable, ValueError) as exc:
        return str(exc)


@st.cache_data(show_spinner=False, max_entries=1024)
def run_analysis(key: str, _scan: Scan, _popts: ProfileOptions, _dopts: DepthDoseOptions
                 ) -> ProfileAnalysis | DepthDoseAnalysis | str:
    del key
    try:
        if _scan.curve.is_profile:
            return analyze_profile(_scan, _popts)
        return analyze_depth_dose(_scan, _dopts)
    except ValueError as exc:
        return str(exc)


NUM2 = st.column_config.NumberColumn(format="%.2f")
NUM1 = st.column_config.NumberColumn(format="%.1f")


def show_frame(df: pd.DataFrame, **kw) -> None:
    cfg = {c: (NUM1 if str(c).endswith("(%)") else NUM2) for c in df.columns if df[c].dtype.kind == "f"}
    cfg.update(kw.pop("column_config", {}))
    st.dataframe(df, hide_index=True, column_config=cfg, **kw)


@st.cache_data(show_spinner=False, max_entries=128)
def aerb_figure(key: str, number: int, _a: ProfileAnalysis, _baseline: ProfileAnalysis | None, dark: bool) -> bytes:
    del key  # what the figure shows
    return aerb_form.figure_png(number, _a, _baseline, DARK if dark else LIGHT)


def show_aerb_form(a: ProfileAnalysis, baseline: ProfileAnalysis | None, table: aerb_form.Table1, t: Theme) -> None:
    """The result of an FFF profile as in the AERB guideline: Figures 1 and 2 and Table 1."""
    key = aerb_form.fingerprint(a, baseline)
    with st.container(horizontal=True):  # side by side, or below each other when the page is narrow
        for number in (1, 2):
            st.image(aerb_figure(key, number, a, baseline, t is DARK), width=520)
    st.markdown("##### AERB Table 1")
    st.html(aerb_form.table1_html(table, t))


def show_warnings(title: str, items: list[str]) -> None:
    if items:
        st.warning(f"**{title}**\n\n" + "\n".join(f"- {w}" for w in items))


def beam_hint(warnings: list[str]) -> None:
    """Where to correct a beam type that the program had to decide itself."""
    if any("not stated in the file" in w and ("beam type" in w or "modality" in w) for w in warnings):
        st.caption("The beam type can be set under *Scans and pairing*, for all scans that do not state it or for single "
                   "scans.")


# ================================================================================================================
with st.sidebar:
    st.title("Gamma analyzer")
    st.caption(f"Check and verify your linac beam data \u00b7 v{__version__}")
    up_ref = st.file_uploader("Baseline (reference) files", accept_multiple_files=True, key="up_ref",
                              help="The commissioning data or the last accepted measurement; several files, and "
                                   "several scans in a file, are fine. " + FORMATS)
    up_meas = st.file_uploader("Measurement files", accept_multiple_files=True, key="up_meas",
                               help="Today's scans. Each is paired with the baseline scan of the same beam, field, "
                                    "depth and SSD; the pairing can be changed under 'Scans and pairing'.")
    show_example = st.toggle("Show the example", key="example",
                             help="Synthetic baseline and measurement files: an FFF beam whose in-plane field is "
                                  "3 mm wider than at commissioning")
    if show_example and (up_ref or up_meas):
        st.caption("Your files are shown; remove them to see the example.")
    if IN_BROWSER:
        st.caption("This app runs in your browser: the files are read here and are not uploaded anywhere.")
    elif ON_THIS_COMPUTER:
        st.caption("This app runs on your computer: the files are read here and are not uploaded anywhere.")
    else:
        st.caption("Files are read by the server running this app and are not stored.")
    st.divider()
    st.markdown(f"Methods: AERB un-flat (FFF) beam guideline and QA format, IEC 60976, NCS-33, IAEA TRS-398; exact "
                f"1D gamma. [Methods and evidence]({REPO_URL}/blob/main/docs/METHODS.md) \u00b7 "
                f"[source]({REPO_URL})\n\n\u26a0\ufe0f {DISCLAIMER}")

uploads: dict[str, list[Upload]] = {"baseline": [Upload(f.name, f.getvalue()) for f in up_ref or []],
                                    "measured": [Upload(f.name, f.getvalue()) for f in up_meas or []]}
using_example = show_example and not (uploads["baseline"] or uploads["measured"])
if using_example:
    uploads = example_uploads()

theme = DARK if getattr(st.context.theme, "type", None) == "dark" else LIGHT
tab_res, tab_scans, tab_set, tab_rep, tab_about = st.tabs(
    ["Results", "Scans and pairing", "Settings", "Report and downloads", "About"])

# -- settings -----------------------------------------------------------------------------------------------------
with tab_set:
    st.subheader("Gamma analysis")
    g1, g2, g3, g4, g5 = st.columns(5)
    dose = g1.number_input("Dose criterion (%)", 0.1, 20.0, 2.0, 0.5, key="dose")
    dta = g2.number_input("Distance criterion (mm)", 0.1, 20.0, 2.0, 0.5, key="dta")
    local = g3.radio("Dose difference", ["global", "local"], key="norm",
                     help="Global: % of the CAX value (profiles) or of Dmax (depth doses). Local: % of the "
                          "baseline dose at each point.") == "local"
    threshold = g4.number_input("Low-dose threshold (%)", 0.0, 50.0, 10.0, 1.0, key="thr",
                                help="Baseline points below this dose are not evaluated.")
    action = g5.number_input("Action level (% of points)", 50.0, 100.0, 95.0, 0.5, key="action",
                             help="A comparison fails when fewer points than this pass (local policy).")
    st.caption("1 %/1 mm and 3 %/3 mm are also computed and shown for information.")

    st.subheader("Parameters")
    p1, p2 = st.columns(2)
    percent_mode = p1.radio(
        "Percent tolerances (symmetry, OAR, PDD)", ["relative", "points"], key="percent",
        format_func=lambda v: {"relative": "relative change (default)", "points": "percentage points"}[v],
        help="AERB writes '2 %'. Relative: 100 x (measured - baseline) / baseline. Points: measured - baseline.")
    edge = p2.selectbox("FFF inflection points", list(EDGE_METHODS), key="edge",
                        format_func=lambda m: EDGE_METHODS[m] + (" (default)" if m == "hill" else ""),
                        help="The Hill fit (NCS-33) was the most reproducible on measured data; see METHODS.md.")
    q1, q2 = st.columns([1, 2])
    region = q1.radio("IEC flattened area from", ["measured", "nominal"], key="region",
                      format_func=lambda r: {"measured": "the measured field width (default)",
                                             "nominal": "the nominal field size"}[r])
    centre = q2.checkbox("Centre each profile on its field centre for gamma", key="centre",
                         help="Removes a set-up shift from the gamma analysis; the parameters are not changed.")
    ionisation = q2.checkbox("Electron depth curves are ionisation curves", key="ionisation",
                             help="Converts I50 to R50 with the TRS-398 relation.")

    st.subheader("Tolerances (deviation from the baseline)")
    st.caption("AERB values, with local defaults where AERB gives none. Edit a value to apply your local policy; "
               "clear it to report the parameter for information only. The report lists every change.")
    tol_original = tolerance_frame(percent_mode)
    tol_edited = st.data_editor(
        tol_original, key=f"tol_{percent_mode}", hide_index=True, disabled=["Applies to", "Parameter", "Unit", "Source"],
        column_order=["Applies to", "Parameter", TOL_COL, "Unit", "Source"],
        column_config={TOL_COL: st.column_config.NumberColumn(min_value=0.01, max_value=100.0, step=0.1,
                                                                          format="%.2f")})
    tolerances, tol_changes = tolerance_set(tol_original, tol_edited)
    if tol_changes:
        st.info("Changed locally: " + "; ".join(tol_changes))

popts = ProfileOptions(edge_method=edge, region=region)
dopts = DepthDoseOptions(ionisation=True if ionisation else None)
criteria = GammaCriteria(dose, dta, local, threshold)
options = ComparisonOptions(
    criteria=criteria, extra_criteria=tuple(GammaCriteria(d, t, local, threshold) for d, t in ((1.0, 1.0), (3.0, 3.0))
                                            if (d, t) != (dose, dta)),
    action_pass_rate=action, percent_mode=percent_mode, centre_profiles=centre, profile=popts, depth_dose=dopts,
    tolerances=tolerances)
opts_key = repr(options)

# -- scans and pairing --------------------------------------------------------------------------------------------
items: dict[str, dict[str, Item]] = {role: {} for role in ROLES}
with tab_scans:
    if not (uploads["baseline"] or uploads["measured"]):
        st.info("Add baseline and measurement files in the sidebar, or switch on 'Show the example'.")
    beam = st.selectbox("Beam type of the scans whose file does not state it", ["auto", "fff", "flattened", "electron"],
                        key="beam", format_func=lambda b: {"auto": "decide from the shape (default)", "fff": "FFF"}.get(b, b),
                        help="w2CAD, RFA-300 and text files often do not say whether a beam is FFF, and the shape of a "
                             "small field cannot show it. What a file states is kept; for single scans use the columns "
                             "Modality and FFF of the table below.")
    t1, t2 = st.columns(2)
    curve_opt = t1.selectbox("Text/CSV files: curve type", ["", *(c.value for c in Curve)], key="curve_opt",
                             format_func=lambda v: v or "guess from the positions",
                             help="Only for plain text/CSV files, which do not say what they contain.")
    unit_opt = t2.selectbox("Text/CSV files: position unit", ["", "mm", "cm"], key="unit_opt",
                            format_func=lambda v: v or "from the header, else mm")
    for role in ROLES:
        for i, up in enumerate(uploads[role], 1):
            try:
                fr = read_upload(up.name, up.data, curve_opt or None, unit_opt or None)
            except Exception as exc:  # noqa: BLE001 - a file that cannot be read is reported, not fatal
                st.error(f"{up.name}: could not be read ({exc})")
                continue
            for w in fr.warnings:
                st.warning(f"{up.name}: {w}")
            for s in fr.scans:
                sid = f"{role[0]}{i}.{s.index}"
                items[role][sid] = Item(sid, s, f"{up.digest}:{s.index}:{curve_opt}:{unit_opt}")

    all_items = [(role, it) for role in ROLES for it in items[role].values()]
    if all_items:
        st.subheader("Set-up of the scans")
        incomplete = [it for _, it in all_items if it.scan.meta.energy is None or it.scan.nominal_field_mm is None]
        with st.expander("Edit the set-up (needed for files that do not state it, such as text/CSV)",
                         expanded=bool(incomplete)):
            st.caption("Values come from the files. A changed value is used for pairing and analysis and is "
                       "listed with the scan's warnings.")
            setup_original = setup_frame(all_items)
            setup_edited = st.data_editor(
                setup_original, key="setup_" + digest(it.fingerprint for _, it in all_items),
                disabled=["Role", "Scan"], hide_index=True,
                column_config={
                    "Curve": st.column_config.SelectboxColumn(options=[c.value for c in Curve], required=True),
                    "Modality": st.column_config.SelectboxColumn(options=["photon", "electron"]),
                    "FFF": st.column_config.SelectboxColumn(options=["yes", "no"]),
                    "Energy": st.column_config.NumberColumn(help="MV or MeV", min_value=0.1, format="%g"),
                    **{c: st.column_config.NumberColumn(min_value=0.0, format="%g") for c in LENGTH_COLS},
                    SWAP_COL: st.column_config.CheckboxColumn(
                        help="For a profile whose positions run in the opposite direction to the baseline")})
        for role in ROLES:
            for sid, it in list(items[role].items()):
                items[role][sid] = fill_beam(apply_setup(it, setup_original.loc[sid], setup_edited.loc[sid]), beam)

        for role, title in (("baseline", "Baseline scans"), ("measured", "Measurement scans")):
            if items[role]:
                st.subheader(title)
                show_frame(pd.DataFrame([{
                    "Scan": it.scan.label, "Description": it.scan.describe(), "Measured": scan_date(it.scan),
                    "Points": it.scan.positions.size,
                    "Range (mm)": f"{it.scan.positions.min():.1f} to {it.scan.positions.max():.1f}",
                    "Warnings": "; ".join(it.scan.warnings)} for it in items[role].values()]))

pairs: list[tuple[Item, Item, bool, list[str]]] = []  # (measured, baseline, force, notes)
unpaired: list[Pairing] = []
mode = "compare" if items["baseline"] and items["measured"] else ("analyse" if all_items else "empty")
if mode == "compare":
    ref_items = list(items["baseline"].values())
    with tab_scans:
        st.subheader("Pairing")
        st.caption("Each measurement is paired automatically with the baseline of the same curve type, beam, "
                   "energy, wedge, field size and centre (\u00b11 mm), off-axis position (\u00b11 mm), depth "
                   "(\u00b10.5 mm) and SSD (\u00b11 mm). Choose another baseline here; a pair that breaks the rule is "
                   "compared only with 'Compare anyway', and the report says so.")
        ref_names = {it.id: f"{it.id}: {it.scan.label} \u00b7 {it.scan.describe()}" for it in ref_items}
        pair_original = pd.DataFrame([{"id": it.id, "Measurement": f"{it.scan.label} \u00b7 {it.scan.describe()}",
                                       "Baseline": "automatic", "Compare anyway": False}
                                      for it in items["measured"].values()]).set_index("id")
        pair_edited = st.data_editor(
            pair_original, key="pair_" + digest([*ref_names.values(), *pair_original["Measurement"]]),
            disabled=["Measurement"], hide_index=True,
            column_config={"Measurement": st.column_config.TextColumn(width="medium"),
                           "Baseline": st.column_config.SelectboxColumn(
                options=["automatic", "none", *ref_names.values()], required=True, width="medium"),
                "Compare anyway": st.column_config.CheckboxColumn(
                    help="Compare even though the set-up differs (the differences are printed in the report)")})
        by_name = {name: rid for rid, name in ref_names.items()}
        plan = resolve_pairs(ref_items, list(items["measured"].values()), {
            mid: PairChoice(by_name.get(row["Baseline"], row["Baseline"]), bool(row["Compare anyway"]))
            for mid, row in pair_edited.iterrows()})
        pairs, unpaired = plan.pairs, plan.unpaired
        show_frame(pd.DataFrame(plan.table, columns=["Measurement", "Baseline", "Pairing"]))

comparisons: list[Comparison] = []
errors: list[str] = []
analyses: list = []
if mode == "compare" and pairs:
    with st.spinner("Comparing the scans\u2026"):
        for m_it, r_it, force, notes in pairs:
            res = run_compare(f"{r_it.fingerprint}|{m_it.fingerprint}|{opts_key}|{force}", r_it.scan, m_it.scan,
                              options, force)
            if isinstance(res, str):
                errors.append(f"{m_it.scan.label} vs {r_it.scan.label}: {res}")
                unpaired.append(Pairing(m_it.scan, None, [f"not compared: {res}"]))
                continue
            if notes:
                res.setup_notes = [*notes, *res.setup_notes]
            comparisons.append(res)
elif mode == "analyse":
    role = "measured" if items["measured"] else "baseline"
    with st.spinner("Analysing the scans\u2026"):
        for it in items[role].values():
            res = run_analysis(f"{it.fingerprint}|{popts!r}|{dopts!r}", it.scan, popts, dopts)
            if isinstance(res, str):
                errors.append(f"{it.scan.label}: {res}")
            else:
                analyses.append(res)

# -- results ------------------------------------------------------------------------------------------------------
with tab_res:
    if using_example:
        st.info("Showing the synthetic example: an FFF beam whose in-plane field is 3 mm wider than at "
                "commissioning. Gamma passes, the field-size parameters do not. Add your own files in the "
                "sidebar to analyse them.")
    for e in errors:
        st.error(e)
    if mode == "empty":
        st.markdown("### Check and verify your linac beam data")
        st.markdown(
            "1. Add the **baseline** files (commissioning or last accepted data) and today's **measurement** files "
            f"in the sidebar. {FORMATS}\n"
            "2. Each measured profile or depth dose is paired with the baseline scan of the same set-up.\n"
            "3. Every pair gets its beam parameters by the AERB method for the beam (AERB un-flat beam method for "
            "FFF), the deviations against the AERB tolerances, and a 1D gamma analysis.\n"
            "4. Download a PDF report for the QA record under *Report and downloads*.\n\n"
            "With measurement files only, the scans are analysed on their own (parameters and AERB acceptance "
            "limits).")
    elif mode == "compare":
        if comparisons:
            status, sentence = overall_verdict(comparisons, len(unpaired))
            word, _, rest = sentence.partition(":")
            show, icon = {"fail": (st.error, ":material/cancel:"), "warn": (st.warning, ":material/help:"),
                          "pass": (st.success, ":material/check_circle:")}[status]
            show(f"**{word}**:{rest}", icon=icon)
        if unpaired:
            n_scans = len(unpaired) + len(comparisons)
            with st.expander(f"**{len(unpaired)} of {n_scans} measured scans not compared**", icon=":material/link_off:",
                             expanded=not comparisons or len(unpaired) <= 2):
                st.markdown("\n".join(f"- {p.measured.label}: {p.measured.describe()} \u2014 " + " ".join(p.notes)
                                      for p in unpaired))
        if comparisons:
            summary = summary_frame(comparisons)
            show_frame(summary, column_config={"\u03b3 pass (%)": st.column_config.NumberColumn(format="%.1f"),
                                               "Findings": st.column_config.TextColumn(width="large")})
            verdicts = [c.verdict for c in comparisons]
            worst = next((verdicts.index(v) for v in ("fail", "incomplete") if v in verdicts), 0)
            pick = st.selectbox("Show comparison", range(len(comparisons)), index=worst, key="pick",
                                format_func=lambda i: f"{i + 1}. {comparisons[i].measured.describe()} "
                                                      f"({'FAIL' if verdicts[i] == 'fail' else verdicts[i]})")
            c = comparisons[pick]
            h1, h2 = st.columns([5, 1])
            h1.markdown(f"#### {pick + 1}. {c.measured.describe()}")
            with h2:
                badge_icon, colour = {"fail": (":material/cancel:", "red"), "incomplete": (":material/help:", "orange"),
                                      "pass": (":material/check:", "green")}[c.verdict]
                st.badge(c.verdict.upper(), icon=badge_icon, color=colour)
            st.caption(f"Measured {c.measured.label} ({scan_date(c.measured)}) \u00b7 baseline {c.reference.label} "
                       f"({scan_date(c.reference)}) \u00b7 {c.reference_analysis.method}")
            if c.overridden:
                st.warning("Compared although the set-up differs: " + "; ".join(c.overridden))
            if c.missing:
                st.warning(f"Not everything could be evaluated: {c.missing}")
            m1, m2, m3, m4 = st.columns(4)
            rate = c.gamma.pass_rate
            m1.metric("\u03b3 pass rate", "\u2013" if rate is None else f"{rate:.1f} %",
                      help=f"{c.gamma.criteria.label}; action level {c.options.action_pass_rate:g} % of the "
                           f"evaluated points")
            m2.metric("Max \u03b3", fmt(c.gamma.maximum))
            n_tol = sum(r.tolerance is not None and r.status in ("pass", "fail") for r in c.rows)
            m3.metric("Out of tolerance", f"{len(c.failures)} of {n_tol}", help="Parameters outside their AERB "
                      "tolerance (deviation from the baseline)")
            checks = [k for k in c.limits if k.scan == "measured"]
            m4.metric("AERB limits met", f"{sum(k.passed is True for k in checks)} of {len(checks)}" if checks else "\u2013",
                      help="AERB acceptance limits on the measured values; '\u2013' when none applies to this scan")
            if aerb_form.is_fff(c.reference_analysis) and aerb_form.is_fff(c.measured_analysis):
                show_aerb_form(c.measured_analysis, c.reference_analysis, aerb_form.comparison_table1(c), theme)
                st.markdown("##### Comparison with the baseline")
            elif getattr(c.reference_analysis, "beam", "") == "fff-small":
                st.caption(aerb_form.SMALL_FIELD_NOTE + ".")
            st.altair_chart(comparison_chart(c, theme), width="stretch", key=f"chart_{pick}")
            st.caption("Point at the chart for the values. Drag to pan; Shift + mouse wheel zooms along the "
                       "position axis; double-click resets.")
            with st.expander("Table view of the chart"):
                show_frame(comparison_table(c), column_config={
                    "gamma": st.column_config.NumberColumn(format="%.3f")})
            st.markdown("##### Gamma analysis")
            show_frame(gamma_frame(c), column_config={"Pass rate (%)": st.column_config.NumberColumn(format="%.1f")})
            tol_df = parameter_frame(c, True)
            if len(tol_df):
                st.markdown("##### Parameters with a tolerance")
                show_frame(tol_df, column_config={"Source": st.column_config.TextColumn(width="large")})
            if c.limits:
                st.markdown("##### AERB acceptance limits")
                show_frame(limits_frame(c.limits))
            other = parameter_frame(c, False)
            if len(other):
                with st.expander("Other parameters (for information)"):
                    show_frame(other)
            texts = [*(f"Measured: {w}" for w in c.measured_analysis.warnings),
                     *(f"Baseline: {w}" for w in c.reference_analysis.warnings), *c.warnings, *c.setup_notes]
            show_warnings("Warnings and set-up notes", texts)
            beam_hint(texts)
            notes = list(dict.fromkeys([*c.reference_analysis.notes, *c.measured_analysis.notes]))
            if notes:
                st.caption("Notes: " + " ".join(notes))
    elif mode == "analyse":
        role = "measurement" if items["measured"] else "baseline"
        st.info(f"Only {role} files: each scan is analysed on its own. Add the other files to compare.")
        if analyses:
            show_frame(analysis_summary_frame(analyses))
            pick = st.selectbox("Show scan", range(len(analyses)), key="pick_a",
                                format_func=lambda i: f"{i + 1}. {analyses[i].scan.describe()}")
            a = analyses[pick]
            st.markdown(f"#### {pick + 1}. {a.scan.describe()}")
            st.caption(f"{a.scan.label} ({scan_date(a.scan)}) \u00b7 {a.method}")
            if aerb_form.is_fff(a):
                show_aerb_form(a, None, aerb_form.table1(a), theme)
            elif a.beam == "fff-small":
                st.caption(aerb_form.SMALL_FIELD_NOTE + ".")
            st.altair_chart(analysis_chart(a, theme), width="stretch", key=f"achart_{pick}")
            with st.expander("Table view of the chart"):
                show_frame(analysis_table(a))
            st.markdown("##### Parameters")
            show_frame(values_frame(a))
            checks = check_limits(a)
            if checks:
                st.markdown("##### AERB acceptance limits")
                show_frame(limits_frame(checks).drop(columns=["Scan"]))
            show_warnings("Warnings", list(a.warnings))
            beam_hint(a.warnings)
            if a.notes:
                st.caption("Notes: " + " ".join(a.notes))

# -- report -------------------------------------------------------------------------------------------------------
with tab_rep:
    if mode == "empty" or not (comparisons or analyses):
        st.info("The report and the downloads appear here once there are results.")
    else:
        st.subheader("PDF report")
        default_title = "Beam data constancy check" if mode == "compare" else "Beam data analysis"
        r1, r2 = st.columns(2)
        title = r1.text_input("Title", default_title, key=f"r_title_{mode}")
        institution = r2.text_input("Institution", key="r_inst", placeholder="Hospital, department")
        r3, r4, r5 = st.columns(3)
        machine = r3.text_input("Machine", key="r_machine", placeholder="as stated in the files")
        measured_by = r4.text_input("Measured by", key="r_meas")
        reviewed_by = r5.text_input("Reviewed by", key="r_rev")
        comments = st.text_area("Comments", key="r_comments", height=80)
        logo_up = st.file_uploader("Logo for the report (PNG or JPEG)", type=["png", "jpg", "jpeg"], key="r_logo")
        sig_parts = [mode, opts_key, title, institution, machine, measured_by, reviewed_by, comments,
                     logo_up.file_id if logo_up else "",
                     *(f"{c.measured.label}|{c.reference.label}|{c.verdict}|{c.gamma.pass_rate}"
                       for c in comparisons), *(a.scan.label for a in analyses), *(p.measured.label for p in unpaired)]
        signature = digest(sig_parts)
        clicked = st.button("Create the PDF report", type="primary", icon=":material/picture_as_pdf:")
        if IN_BROWSER:  # Python and the page share one thread there: no spinner is shown while it draws
            st.caption(drawing_time(len(comparisons) or len(analyses)))
        if clicked:
            from gamma_analyzer.report import ReportInfo, analysis_report, comparison_report

            info = ReportInfo(title=title or default_title, institution=institution, machine=machine,
                              measured_by=measured_by, reviewed_by=reviewed_by, comments=comments,
                              logo=logo_up.getvalue() if logo_up else None, created=datetime.now())
            with st.spinner("Drawing the report\u2026"):
                try:
                    pdf = (comparison_report(comparisons, unpaired, info) if mode == "compare"
                           else analysis_report(analyses, info))
                except ImportError as exc:
                    st.error(str(exc))
                    pdf = None
            if pdf:
                st.session_state.pdf = (signature, pdf, f"gamma_report_{info.created:%Y%m%d_%H%M}.pdf")
        stored = st.session_state.get("pdf")
        if stored and stored[0] == signature:
            st.download_button("Download the PDF report", stored[1], stored[2], "application/pdf", type="primary",
                               icon=":material/download:")
        elif stored:
            st.caption("The results or the report details changed: create the PDF again.")

        st.subheader("Data")
        stamp = datetime.now().strftime("%Y%m%d")
        d1, d2, d3 = st.columns(3)
        if mode == "compare":
            d1.download_button("Results (CSV)", comparison_csv(comparisons), f"gamma_results_{stamp}.csv", "text/csv",
                               width="stretch")
            doc = document("comparison", [comparison_dict(c) for c in comparisons],
                           {"baseline": [u.name for u in uploads["baseline"]],
                            "measured": [u.name for u in uploads["measured"]]})
            d2.download_button("Results (JSON)", json.dumps(doc, indent=2, ensure_ascii=False),
                               f"gamma_results_{stamp}.json", "application/json", width="stretch")
            if comparisons:
                k = st.session_state.get("pick", 0)
                k = k if isinstance(k, int) and 0 <= k < len(comparisons) else 0
                d3.download_button(f"Gamma curve of comparison {k + 1} (CSV)", gamma_curve_csv(comparisons[k]),
                                   f"gamma_curve_{k + 1}_{stamp}.csv", "text/csv", width="stretch")
        else:
            d1.download_button("Parameters (CSV)", analysis_csv(analyses), f"beam_parameters_{stamp}.csv", "text/csv",
                               width="stretch")
            doc = document("analysis", [analysis_dict(a) for a in analyses],
                           {"files": [u.name for r in ROLES for u in uploads[r]]})
            d2.download_button("Parameters (JSON)", json.dumps(doc, indent=2, ensure_ascii=False),
                               f"beam_parameters_{stamp}.json", "application/json", width="stretch")

# -- about --------------------------------------------------------------------------------------------------------
with tab_about:
    st.markdown(f"""
### What this tool does

It compares water-tank scans of a linear accelerator (profiles and depth doses) with their reference data, so that
a change of the beam since commissioning is seen early.

* **FFF photon profiles** are analysed by the **AERB un-flat beam method** (AERB guideline 2012 and QA format,
  section 6): inflection points (Hill fit, NCS-33), their separation, RDV, penumbra between 1.6 x RDV and
  0.4 x RDV, X90/X75/X60 lateral widths, OAR at \u00b13 cm and IEC symmetry. FFF fields below 10x10 follow AERB
  rule 2(c).
* **Flattened photon profiles**: IEC 60976 flatness and symmetry, 50 % field size, 80-20 % penumbra.
  **Electron profiles**: the AERB/IEC electron definitions.
* **Depth doses**: dmax (polynomial fit of the peak), PDD at 5, 10 and 20 cm, PDD20,10, TRS-398 TPR20,10
  estimates, surface dose; for electrons R100, R90, R80, R50, Rp, z_ref and the X-ray contamination.
* **Gamma**: exact 1D gamma (Low 1998; distance to the nearest segment, so no search grid), global or local,
  with a low-dose threshold and pass rates by region.

### How it was checked

Every formula is tested against analytic beams whose true values are known, against brute-force and PyMedPhys
gamma, and against pylinac's NCS-33 edges. The program was then run on 1,592 published beam scans, and a second
calculation that uses none of its code confirmed the results of 920 of them:
[VALIDATION.md]({REPO_URL}/blob/main/docs/VALIDATION.md).
The methods, their measured accuracy and the open points are in [METHODS.md]({REPO_URL}/blob/main/docs/METHODS.md) and
[RESEARCH.md]({REPO_URL}/blob/main/docs/RESEARCH.md).

### Your data

{where_files_go()}

### Limits

{DISCLAIMER} Tolerances are the AERB values, with local defaults where AERB gives none; check them against your
own QA programme under *Settings*. Version {__version__}, MIT licence.
""")
