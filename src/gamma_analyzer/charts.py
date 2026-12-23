"""Interactive charts for the web app, in Altair (which comes with Streamlit).

The colour rule is the one of the PDF figures (see plots.py): baseline blue, measurement orange, dose difference
and gamma in ink, gamma values above 1 in the status red with a legend entry. The three panels of a comparison
share their x axis: drag to pan and Shift + wheel to zoom along x (double-click resets). Moving the pointer shows a
vertical rule at the nearest reference point, and the tooltip lists every quantity there. Every chart has a table
view in the app (``comparison_table``, ``analysis_table``).
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from .compare import Comparison
from .depthdose import DepthDoseAnalysis
from .gamma import PASS_EPS
from .plots import LIGHT, Theme, curve_of, key_points, norm_phrase, pair_curves
from .profiles import ProfileAnalysis

FAIL_LABEL = "\u03b3 > 1 (fails)"
ZOOM = "wheel![event.shiftKey]"  # zoom only with Shift held, so the mouse wheel still scrolls the page


def comparison_table(c: Comparison) -> pd.DataFrame:
    """The curves and the gamma analysis on the reference positions: the table view of the comparison chart."""
    pc = pair_curves(c)
    return pd.DataFrame({
        "position_mm": pc.x,
        "baseline_pct": c.gamma.reference,
        "measured_pct": pc.measured_on_x,
        "difference_pct": pc.dose_difference,
        "gamma": np.where(pc.evaluated, pc.gamma, np.nan),
        "region": pc.region,
    })


def analysis_table(a: ProfileAnalysis | DepthDoseAnalysis) -> pd.DataFrame:
    x, y, _, _ = curve_of(a)
    return pd.DataFrame({"position_mm": x, "dose_pct": y})


def _x(title: str | None, domain: list[float]) -> alt.X:
    return alt.X("x:Q", title=title, scale=alt.Scale(domain=domain, nice=False, zero=False),
                 axis=alt.Axis(grid=True, labels=title is not None))


def _ref_rule(y: float, label: str, x_end: float, t: Theme) -> alt.LayerChart:
    data = pd.DataFrame({"y": [y], "x": [x_end], "label": [label]})
    rule = alt.Chart(data).mark_rule(color=t.ink2, strokeWidth=1.5, strokeDash=[6, 4]).encode(y="y:Q")
    text = alt.Chart(data).mark_text(align="right", baseline="bottom", dx=-2, dy=-2, color=t.ink2,
                                     fontSize=11).encode(x="x:Q", y="y:Q", text="label:N")
    return rule + text


def comparison_chart(c: Comparison, t: Theme = LIGHT, height: int = 270) -> alt.VConcatChart:
    pc = pair_curves(c)
    xs = np.concatenate([pc.reference_x, pc.measured_x])
    domain = [float(np.nanmin(xs)), float(np.nanmax(xs))]
    curves = pd.concat([pd.DataFrame({"x": pc.reference_x, "y": pc.reference_y, "series": "Baseline"}),
                        pd.DataFrame({"x": pc.measured_x, "y": pc.measured_y, "series": "Measured"})])
    table = comparison_table(c).rename(columns={"position_mm": "x"})
    # one named hover selection per panel (a selection shared by several layered views is attached to the wrong
    # layer by Altair); the crosshair rule shows in every panel when any panel is hovered
    hovers = [alt.selection_point(name=f"hover_{i}", nearest=True, on="pointermove", fields=["x"], empty=False,
                                  clear="pointerout") for i in range(3)]
    # written out: combining selections with "|" drops their empty=False, which would draw every rule
    any_hover = {"or": [{"param": h.name, "empty": False} for h in hovers]}
    zooms = [alt.selection_interval(name=f"zoom_{i}", bind="scales", encodings=["x"], zoom=ZOOM) for i in range(3)]
    tip = [alt.Tooltip("x:Q", title=pc.x_label, format=".1f"),
           alt.Tooltip("baseline_pct:Q", title="Baseline (%)", format=".2f"),
           alt.Tooltip("measured_pct:Q", title="Measured (%)", format=".2f"),
           alt.Tooltip("difference_pct:Q", title="Difference (%)", format="+.2f"),
           alt.Tooltip("gamma:Q", title="Gamma", format=".2f"),
           alt.Tooltip("region:N", title="Region")]

    def crosshair(i: int, x_title: str | None) -> alt.LayerChart:
        base = alt.Chart(table).encode(x=_x(x_title, domain))
        pick = (base.mark_point(opacity=0, size=1).encode(tooltip=tip).add_params(hovers[i], zooms[i])
                .properties(name=f"pick_{i}"))
        rule = base.mark_rule(color=t.ink2, strokeWidth=1).transform_filter(any_hover)
        return pick + rule

    # 1: the curves
    color = alt.Color("series:N", scale=alt.Scale(domain=["Baseline", "Measured"], range=[t.baseline, t.measured]),
                      legend=alt.Legend(title=None, orient="top", direction="horizontal"))
    lines = alt.Chart(curves).mark_line(strokeWidth=2, strokeJoin="round", strokeCap="round").encode(
        x=_x(None, domain), y=alt.Y("y:Q", title=f"% of {pc.norm_label}"), color=color)
    kind = "Profiles" if pc.profile else "Depth doses"
    top = (lines + crosshair(0, None)).properties(height=height, title=f"{kind}, normalised to {norm_phrase(pc.norm_label)}")

    # 2: dose difference
    crit = pc.criteria
    dd = pc.dose_difference
    ev = pc.evaluated & np.isfinite(dd)
    peak = float(np.max(np.abs(dd[ev]))) if ev.any() else 1.0
    lim = min(max(1.15 * peak, 1.5 * crit.dose_pct, 1.0), 10.0)
    diff_data = table[np.isfinite(table["difference_pct"])]
    diff = alt.Chart(diff_data).mark_line(strokeWidth=2, color=t.pair_ink).encode(
        x=_x(None, domain), y=alt.Y("difference_pct:Q", title="%",
                                    scale=alt.Scale(domain=[-lim, lim], clamp=True, nice=False)))
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color=t.axis, strokeWidth=1).encode(y="y:Q")
    layers = [zero, diff]
    if not crit.local:
        layers += [_ref_rule(crit.dose_pct, f"+{crit.dose_pct:g} %", domain[1], t),
                   _ref_rule(-crit.dose_pct, f"\u2212{crit.dose_pct:g} %", domain[1], t)]
    middle = alt.layer(*layers, crosshair(1, None)).properties(
        height=int(height * 0.42), title=f"Dose difference, measured \u2212 baseline (% of {pc.norm_label})")

    # 3: gamma
    gdata = table[np.isfinite(table["gamma"])]
    gmax = float(gdata["gamma"].max()) if len(gdata) else 0.0
    ytop = max(1.5, min(1.1 * gmax, 3.0))
    gy = alt.Y("gamma:Q", title="\u03b3", scale=alt.Scale(domain=[0.0, ytop], clamp=True, nice=False))
    gline = alt.Chart(gdata).mark_line(strokeWidth=2, color=t.pair_ink).encode(x=_x(pc.x_label, domain), y=gy)
    glayers = [gline, _ref_rule(1.0, "\u03b3 = 1", domain[1], t)]
    fails = gdata[gdata["gamma"] > 1.0 + PASS_EPS].assign(status=f"{FAIL_LABEL}: {int((gdata['gamma'] > 1.0 + PASS_EPS).sum())} points")
    if len(fails):  # the legend names the red points, so it appears only when there are some
        glayers.append(alt.Chart(fails).mark_circle(size=64, opacity=1, stroke=t.surface, strokeWidth=2).encode(
            x=_x(pc.x_label, domain), y=gy,
            color=alt.Color("status:N", scale=alt.Scale(range=[t.fail]),
                            legend=alt.Legend(title=None, orient="top", direction="horizontal"))))
    rate = c.gamma.pass_rate
    gtitle = f"Gamma, {crit.label}: " + ("no points evaluated" if rate is None else f"{rate:.1f} % pass")
    bottom = alt.layer(*glayers, crosshair(2, pc.x_label)).properties(height=int(height * 0.42), title=gtitle)

    return (alt.vconcat(top, middle, bottom, spacing=14)
            .resolve_scale(x="shared", color="independent")
            .resolve_legend(color="independent")
            .configure_title(anchor="start", fontSize=13, fontWeight="bold", color=t.ink)
            .configure_view(strokeWidth=0)
            .configure_axis(gridColor=t.grid, domainColor=t.axis, tickColor=t.axis, labelColor=t.ink2,
                            titleColor=t.ink2))


def analysis_chart(a: ProfileAnalysis | DepthDoseAnalysis, t: Theme = LIGHT, height: int = 320) -> alt.LayerChart:
    x, y, x_label, norm = curve_of(a)
    data = pd.DataFrame({"x": x, "y": y})
    domain = [float(np.nanmin(x)), float(np.nanmax(x))]
    hover = alt.selection_point(name="hover", nearest=True, on="pointermove", fields=["x"], empty=False,
                                clear="pointerout")
    zoom = alt.selection_interval(name="zoom", bind="scales", encodings=["x"], zoom=ZOOM)
    base = alt.Chart(data).encode(x=_x(x_label, domain))
    line = base.mark_line(strokeWidth=2, color=t.single).encode(y=alt.Y("y:Q", title=f"% of {norm}"))
    pick = base.mark_point(opacity=0, size=1).encode(
        y="y:Q", tooltip=[alt.Tooltip("x:Q", title=x_label, format=".1f"),
                          alt.Tooltip("y:Q", title=f"% of {norm}", format=".2f")]).add_params(hover, zoom).properties(
        name="pick")
    rule = base.mark_rule(color=t.ink2, strokeWidth=1).transform_filter(hover)
    marks = pd.DataFrame([{"x": m.x, "y": m.y, "label": m.label} for m in key_points(a)])
    layers = [line, pick, rule]
    if len(marks):
        mid = (domain[0] + domain[1]) / 2
        marks["align"] = np.where(marks["x"] > mid, "right", "left")
        dots = alt.Chart(marks).mark_circle(size=64, opacity=1, color=t.single, stroke=t.surface,
                                            strokeWidth=2).encode(x="x:Q", y="y:Q")
        left = alt.Chart(marks[marks["align"] == "left"]).mark_text(align="left", dx=7, dy=-8, color=t.ink,
                                                                    fontSize=11).encode(x="x:Q", y="y:Q",
                                                                                        text="label:N")
        right = alt.Chart(marks[marks["align"] == "right"]).mark_text(align="right", dx=-7, dy=-8, color=t.ink,
                                                                      fontSize=11).encode(x="x:Q", y="y:Q",
                                                                                          text="label:N")
        layers += [dots, left, right]
    kind = "Profile" if isinstance(a, ProfileAnalysis) else "Depth dose"
    return (alt.layer(*layers).properties(height=height, title=f"{kind}, normalised to {norm_phrase(norm)}")
            .configure_title(anchor="start", fontSize=13, fontWeight="bold", color=t.ink)
            .configure_view(strokeWidth=0)
            .configure_axis(gridColor=t.grid, domainColor=t.axis, tickColor=t.axis, labelColor=t.ink2,
                            titleColor=t.ink2))
