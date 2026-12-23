"""The FFF result in the form of the AERB guideline "Quality Assurance/Acceptance Test for Un-flat (FFF) beam" (2012).

* Figure 1: inflection points IPL and IPR, RDV, the penumbra points Pa and Pb, and the high gradient region (S, E, h);
* Figure 2: degree of un-flatness (X90, X75, X60);
* Table 1: field size, separation of the inflection points, X90/X75/X60, symmetry and penumbra with their tolerances.

The app and the PDF report use the same drawing functions and the same table data. All numbers come from the profile
analysis. S and E are drawn for illustration: they are where the gradient has fallen to half of its maximum, and no result
depends on them (the inflection point follows its mathematical definition, not the h/2 approximation).
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape

import numpy as np

from .compare import Comparison
from .model import Curve
from .plots import LIGHT, MPL_RC, Page, Theme, _figure, _panel_title, require_matplotlib
from .preprocess import interp
from .profiles import ProfileAnalysis
from .protocols.aerb import Tolerance, ToleranceSet

STEEP_FRACTION = 0.5  # S and E: gradient relative to its maximum
STEEP_REACH_MM = 25.0
FOOTNOTE = "* Tolerance with respect to baseline values"
SMALL_FIELD_NOTE = ("FFF field below 10x10, evaluated with the methods for flattened beams (AERB 2(c)): AERB Figures 1 and 2 "
                    "and Table 1 do not apply")


def is_fff(a: object) -> bool:
    """True for a profile analysed by the un-flat beam method, which is shown with the AERB figures and table."""
    return isinstance(a, ProfileAnalysis) and a.beam == "fff"


# -- high gradient region -----------------------------------------------------------------------------------------
def steep_region(a: ProfileAnalysis, side: int) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """(position, dose) of S and E, the start and the end of the high gradient region on one side."""
    ip = a.get("ip_left" if side < 0 else "ip_right")
    if ip is None:
        return None
    near = np.abs(a.x - ip) <= STEEP_REACH_MM
    if near.sum() < 5:
        return None
    half = max(1.5, 2.0 * float(np.median(np.diff(a.x[near]))))
    grid = np.arange(-STEEP_REACH_MM, STEEP_REACH_MM + 0.05, 0.1)  # distance outward from the inflection point
    grid = grid[(ip + side * grid >= a.x[0]) & (ip + side * grid <= a.x[-1])]

    def slope(d: float) -> float:
        sel = np.abs(a.x - (ip + side * d)) <= half + 1e-9
        return abs(float(np.polyfit(a.x[sel], a.p[sel], 1)[0])) if sel.sum() >= 2 else np.nan

    g = np.array([slope(d) for d in grid])
    centre = int(np.argmin(np.abs(grid)))
    low = g < STEEP_FRACTION * g[centre]
    inner, outer = np.nonzero(low[:centre])[0], np.nonzero(low[centre:])[0]
    if not inner.size or not outer.size:
        return None
    s, e = (float(ip + side * grid[i]) for i in (int(inner[-1]), centre + int(outer[0])))
    ps, pe = interp(a.x, a.p, s), interp(a.x, a.p, e)
    return None if ps is None or pe is None else ((s, ps), (e, pe))


# -- figures ------------------------------------------------------------------------------------------------------
def _axes(fig, box: tuple[float, float, float, float], title: str, a: ProfileAnalysis, baseline: ProfileAnalysis | None,
          t: Theme, covered: tuple[int, ...] = ()):
    """The frame of both figures: 0-120 % on an axis through the CAX (without the numbers a label would cover), dotted
    grid, the profile."""
    from matplotlib.lines import Line2D

    page = Page(fig)
    x0, y0, w, h = box
    top, bottom = 10.0, 9.0
    ax = fig.add_axes(page.rect(x0 + 2.0, y0 + top, w - 4.0, h - top - bottom))
    ax.set_facecolor(t.surface)
    ax.grid(True, color=t.axis, linewidth=0.5, linestyle=(0, (1, 2.5)))
    ax.set_axisbelow(True)
    for name in ("top", "right", "left"):
        ax.spines[name].set_visible(False)
    ax.spines["bottom"].set_color(t.ink2)
    edges = [abs(e.position) for e in a.edges if e is not None and e.position is not None]
    reach = max(1.02 * abs(float(a.x[0])), 1.02 * abs(float(a.x[-1])), *(1.55 * e for e in edges))  # room for the labels
    ax.set_xlim(-reach, reach)
    ax.set_ylim(0.0, 120.0)
    ax.set_yticks(range(0, 121, 10))
    ax.tick_params(axis="x", colors=t.ink2, labelsize=6.5, length=2.0, width=0.5)
    ax.tick_params(axis="y", length=0, labelleft=False)
    ax.axvline(0.0, color=t.ink2, linewidth=0.7, zorder=2)
    for v in sorted(set(range(10, 121, 10)) - set(covered)):
        ax.text(0.0, v + 0.4, f"{v} ", ha="right", va="bottom", fontsize=5.4, color=t.ink2, zorder=6)
    if baseline is not None:
        ax.plot(baseline.x, baseline.p, color=t.baseline, linewidth=0.9, zorder=3)
        ax.legend([Line2D([], [], color=t.measured, linewidth=1.6), Line2D([], [], color=t.baseline, linewidth=1.2)],
                  ["Measured (marked)", "Baseline"], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False,
                  fontsize=6.0, labelcolor=t.ink2, handlelength=1.6, borderaxespad=0.1, columnspacing=1.0)
    ax.plot(a.x, a.p, color=t.single if baseline is None else t.measured, linewidth=1.3, zorder=4)
    ax.set_xlabel("Distance from central axis (mm)", fontsize=6.8, color=t.ink2)
    ax.text(0.0, 1.015, "Relative dose (%)", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.0, color=t.ink2)
    _panel_title(page, x0 + 2.0, y0 + 5.0, title, t)
    return ax, reach


def _arrow(ax, x0: float, x1: float, y: float, t: Theme, style: str = "-|>", width: float = 0.8) -> None:
    ax.annotate("", (x1, y), xytext=(x0, y), zorder=5,
                arrowprops=dict(arrowstyle=style, color=t.ink, linewidth=width, shrinkA=0, shrinkB=0, mutation_scale=6))


def _pointer(ax, text: str, point: tuple[float, float], label: tuple[float, float], ha: str, t: Theme, size: float = 6.4
             ) -> None:
    ax.annotate(text, point, xytext=label, ha=ha, va="center", fontsize=size, color=t.ink, zorder=7, parse_math=True,
                bbox=dict(facecolor=t.surface, edgecolor="none", pad=0.5),
                arrowprops=dict(arrowstyle="-|>", color=t.ink2, linewidth=0.6, shrinkA=1, shrinkB=2, mutation_scale=5))


def draw_figure1(fig, box: tuple[float, float, float, float], a: ProfileAnalysis, baseline: ProfileAnalysis | None = None,
                 t: Theme = LIGHT) -> None:
    """AERB Figure 1: inflection points, RDV and penumbra."""
    ax, reach = _axes(fig, box, "AERB Figure 1: inflection points and penumbra", a, baseline, t)
    for side, name in ((-1, "left"), (+1, "right")):
        edge = a.edges[0 if side < 0 else 1]
        if edge is None or edge.position is None or edge.rdv is None:
            ax.text(side * 0.97 * reach, 60.0, f"{name} field edge\nnot in the scan", ha="left" if side < 0 else "right",
                    va="center", fontsize=6.4, color=t.fail)
            continue
        ip, rdv = edge.position, edge.rdv
        if edge.slope:  # the straight line through the inflection point
            y = np.array([max(0.0, rdv - 45.0), rdv + 45.0])
            ax.plot(ip - side * (y - rdv) / edge.slope, y, color=t.ink, linewidth=0.7, zorder=3)
        outer = a.outer[0 if side < 0 else 1]
        pen = a.get(f"penumbra_{name}")
        points = [(ip, rdv, r"$\mathrm{IP_L}$" if side < 0 else r"$\mathrm{IP_R}$", 0.0)]
        if outer is not None:
            points.append((outer, 0.4 * rdv, r"$\mathrm{P_b}$", -3.0))
            if pen is not None:
                points.append((outer - side * pen, 1.6 * rdv, r"$\mathrm{P_a}$", 3.0))
        for px, py, text, dy in points:
            _arrow(ax, 0.0, px, py, t)
            ax.plot([px], [py], "o", markersize=2.6, color=t.ink, zorder=6)
            if side < 0 or "IP" in text:
                _pointer(ax, f"{text}  {px:.1f}".replace("-", "\u2212"), (px, py), (side * 0.99 * reach, py + dy),
                         "left" if side < 0 else "right", t)
        if side < 0:
            for factor, text in ((1.6, "1.6 \u00d7 RDV"), (1.0, "RDV"), (0.4, "0.4 \u00d7 RDV")):
                if factor * rdv < 100.0:
                    ax.text(-0.08 * reach, factor * rdv + 0.8, f"{text} = {factor * rdv:.1f} %", ha="right", va="bottom",
                            fontsize=5.5, color=t.ink, zorder=6)
        else:
            region = steep_region(a, side)
            if region is not None:
                (xs, ys), (xe, ye) = region
                xh = 0.62 * ip
                for px, py in region:
                    ax.plot([xh - 0.04 * reach, px], [py, py], color=t.ink2, linewidth=0.6, zorder=3)
                    ax.plot([px], [py], "o", markersize=2.6, markerfacecolor=t.surface, markeredgecolor=t.ink, zorder=6)
                ax.annotate("", (xh, ys), xytext=(xh, ye), zorder=5, arrowprops=dict(
                    arrowstyle="<|-|>", color=t.ink, linewidth=0.9, shrinkA=0, shrinkB=0, mutation_scale=6))
                ax.text(xh - 0.02 * reach, 0.45 * ys + 0.55 * ye, "h", ha="right", va="center", fontsize=7.5, color=t.ink,
                        zorder=7)
                _pointer(ax, "S", (xs, ys), (0.99 * reach, ys + 8.0), "right", t, 7.0)
                _pointer(ax, "E", (xe, ye), (0.99 * reach, min(ye + 7.0, rdv - 9.0)), "right", t, 7.0)


def draw_figure2(fig, box: tuple[float, float, float, float], a: ProfileAnalysis, baseline: ProfileAnalysis | None = None,
                 t: Theme = LIGHT) -> None:
    """AERB Figure 2: degree of un-flatness."""
    ax, _ = _axes(fig, box, "AERB Figure 2: degree of un-flatness", a, baseline, t, covered=(80, 70, 50))
    for level in (90, 75, 60):
        left, right, width = (a.get(f"x{level}_{k}") for k in ("left", "right", "width"))
        for side, distance in ((-1, left), (+1, right)):
            if distance is not None:
                _arrow(ax, 0.0, side * distance, float(level), t)
        shown = "not reached" if width is None else f"{width / 10.0:.2f} cm"
        ax.text(0.0, level - 1.4, rf"$\mathrm{{X_{{{level}}}}}$ = {shown}", ha="center", va="top", fontsize=6.6, color=t.ink,
                zorder=7, parse_math=True, bbox=dict(facecolor=t.surface, edgecolor="none", pad=0.6))


def draw_figures(fig, box: tuple[float, float, float, float], a: ProfileAnalysis, baseline: ProfileAnalysis | None = None,
                 t: Theme = LIGHT) -> None:
    """Both figures side by side."""
    x, y, w, h = box
    draw_figure1(fig, (x, y, w / 2, h), a, baseline, t)
    draw_figure2(fig, (x + w / 2, y, w / 2, h), a, baseline, t)


def figure_png(number: int, a: ProfileAnalysis, baseline: ProfileAnalysis | None = None, t: Theme = LIGHT,
               width_mm: float = 105.0, height_mm: float = 82.0, dpi: int = 200) -> bytes:
    """AERB Figure 1 or 2 as a PNG image."""
    require_matplotlib()
    import matplotlib

    with matplotlib.rc_context(MPL_RC):
        fig = _figure(width_mm, height_mm, t)
        {1: draw_figure1, 2: draw_figure2}[number](fig, (0.0, 0.0, width_mm, height_mm), a, baseline, t)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor=t.surface)
    return buf.getvalue()


def fingerprint(*analyses: ProfileAnalysis | None) -> str:
    """Identifies what the figures show, for a cache."""
    h = hashlib.sha1()
    for a in analyses:
        h.update(b"-" if a is None else a.x.tobytes() + a.p.tobytes() + repr([(v.key, v.value) for v in a.values.values()]
                                                                            ).encode())
    return h.hexdigest()


# -- table 1 ------------------------------------------------------------------------------------------------------
@dataclass
class TableCell:
    main: str
    sub: str = ""
    failed: bool = False


@dataclass
class Table1:
    """Rows of ten cells: field size, separation, X90, X75, X60, tolerance, symmetry, tolerance, penumbra, tolerance."""

    rows: list[list[TableCell]] = field(default_factory=list)


#: (title, titles below it) as in the guideline
HEADER = (("Collimator set field size (cm x cm)", ()), ("Separation between IPL & IPR (cm)", ()), ("X90 % (cm)", ()),
          ("X75 % (cm)", ()), ("X60 % (cm)", ()), ("Tolerance", ()), ("Symmetry", ("Measured", "Tolerance")),
          ("Penumbra (mm)", ("Measured", "Tolerance")))
NONE = "\u2013"
CROSS = " \u2717"


def _cm(v: float | None) -> str:
    return NONE if v is None else f"{v / 10.0:.2f}"


def _mm(v: float | None) -> str:
    return NONE if v is None else f"{v:.1f}"


def _field(a: ProfileAnalysis) -> str:
    m = a.scan.meta
    sides = [m.field_crossplane_mm, m.field_inplane_mm]
    return "not stated" if sides == [None, None] else " x ".join("?" if s is None else f"{s / 10.0:g}" for s in sides)


def _tolerance(tolerances: dict[str, Tolerance], keys: Sequence[str]) -> str:
    """The tolerance of a column; the different ones when they were changed locally."""
    texts = [f"\u00b1 {t.limit:g} {'mm' if t.kind == 'mm' else '%'}*" for k in keys if (t := tolerances.get(k)) is not None]
    return " / ".join(dict.fromkeys(texts)) or "none"


LENGTH_KEYS = ("ip_separation", *(f"x{n}_{k}" for n in (90, 75, 60) for k in ("width", "left", "right")))


def _table_row(a: ProfileAnalysis, role: str, tolerances: dict[str, Tolerance] | None, failed: set[str]) -> list[TableCell]:
    plane = {Curve.INPLANE: "in-plane", Curve.CROSSPLANE: "cross-plane", Curve.DIAGONAL: "diagonal"}.get(a.scan.curve, "")
    depth = a.scan.meta.depth_mm
    where = ", ".join(x for x in (plane, None if depth is None else f"depth {depth / 10.0:g} cm") if x)
    tol = (lambda keys: "baseline") if tolerances is None else (lambda keys: _tolerance(tolerances, keys))

    def lateral(level: int) -> TableCell:
        left, right = a.get(f"x{level}_left"), a.get(f"x{level}_right")
        keys = {f"x{level}_{k}" for k in ("width", "left", "right")}
        return TableCell(_cm(a.get(f"x{level}_width")), f"L {_cm(left)}  R {_cm(right)}", bool(keys & failed))

    sym = a.get("symmetry")
    return [TableCell(_field(a), f"{role}, {where}" if role and where else role or where),
            TableCell(_cm(a.get("ip_separation")), "", "ip_separation" in failed),
            lateral(90), lateral(75), lateral(60), TableCell(tol(LENGTH_KEYS)),
            TableCell(NONE if sym is None else f"{sym:.2f} %", "", "symmetry" in failed), TableCell(tol(("symmetry",))),
            TableCell(f"L {_mm(a.get('penumbra_left'))}  R {_mm(a.get('penumbra_right'))}", "",
                      bool({"penumbra_left", "penumbra_right"} & failed)),
            TableCell(tol(("penumbra_left", "penumbra_right")))]


def table1(a: ProfileAnalysis) -> Table1:
    """Table 1 of one scan, for example of the baseline measurement itself."""
    return Table1([_table_row(a, "measured", ToleranceSet().for_kind("profile:fff"), set())])


def comparison_table1(c: Comparison) -> Table1:
    """Table 1 of a measurement, below the row of its baseline; values out of tolerance are marked."""
    failed = {r.key for r in c.failures}
    return Table1([_table_row(c.reference_analysis, "baseline", None, set()),
                   _table_row(c.measured_analysis, "measured", c.options.tolerances.for_kind(c.kind), failed)])


def table1_html(table: Table1, t: Theme = LIGHT) -> str:
    """Table 1 with the merged header cells of the guideline, for the app."""
    line = f"border:1px solid {t.ink2};padding:4px 3px;line-height:1.35;text-align:center;vertical-align:top;"
    names = {"Separation between IPL & IPR (cm)": "Separation between IP<sub>L</sub> &amp; IP<sub>R</sub> (cm)",
             **{f"X{n} % (cm)": f"X<sub>{n}&nbsp;%</sub> (cm)" for n in (90, 75, 60)}}
    top = "".join(f"<th style='{line}' {f'colspan={len(sub)}' if sub else 'rowspan=2'}>{names.get(title, escape(title))}</th>"
                  for title, sub in HEADER)
    second = "".join(f"<th style='{line}'>{s}</th>" for _, sub in HEADER for s in sub)
    body = ""
    for row in table.rows:
        body += "<tr>"
        for cell in row:
            mark = f"color:{t.fail};font-weight:700;" if cell.failed else ""
            sub = f"<br><small style='color:{t.ink2};font-weight:400'>{escape(cell.sub)}</small>" if cell.sub else ""
            body += f"<td style='{line}{mark}'>{escape(cell.main)}{CROSS if cell.failed else ''}{sub}</td>"
        body += "</tr>"
    note = f";{CROSS} out of tolerance" if any(c.failed for r in table.rows for c in r) else ""
    return (f"<div style='overflow-x:auto'><table style='border-collapse:collapse;width:100%;font-size:clamp(0.68rem,1.05vw,0.88rem);color:{t.ink}'>"
            f"<thead><tr>{top}</tr><tr>{second}</tr></thead><tbody>{body}</tbody></table>"
            f"<small style='color:{t.ink2}'>{FOOTNOTE}. L, R: distance left and right of the central axis"
            f"{note}.</small></div>")
