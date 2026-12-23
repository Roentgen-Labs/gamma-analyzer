"""Figures of comparisons and analyses: the curves behind them (plain numpy) and matplotlib drawings.

One colour rule holds in every figure, in the PDF report and in the app: the baseline is the first series colour
(blue) and the measurement the second (orange). The dose difference and the gamma index describe the pair, so they
are drawn in ink; only gamma values above 1 carry a status colour, and the legend names them, so colour never
carries meaning alone. Reference lines (gamma = 1, the dose criterion) are dashed, in the secondary ink, and
labelled at their right end. The palette is the validated default of the Roentgen Labs charts (light and dark
steps checked for colour-vision deficiency and contrast).

matplotlib is imported only by the drawing functions: ``pip install "gamma-analyzer[pdf]"``.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

from .compare import Comparison
from .depthdose import DepthDoseAnalysis
from .gamma import PASS_EPS, GammaCriteria
from .profiles import ProfileAnalysis


@dataclass(frozen=True)
class Theme:
    surface: str
    ink: str  # primary text
    ink2: str  # secondary text: ticks, axis titles, legend, reference lines
    grid: str
    axis: str
    baseline: str  # series 1
    measured: str  # series 2
    single: str  # a single curve (analysis without a baseline): series 1
    pair_ink: str  # dose difference and gamma
    fail: str  # status "critical"
    good: str  # status "good"
    warn: str  # status "warning"


LIGHT = Theme(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2", baseline="#257de0",
              measured="#f47230", single="#257de0", pair_ink="#191919", fail="#dc3c3d", good="#0aac23",
              warn="#fbb315")
DARK = Theme(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747", baseline="#338ced",
             measured="#e76624", single="#338ced", pair_ink="#efefef", fail="#dc3c3d", good="#0aac23",
             warn="#fbb315")

MPL_RC = {
    "font.family": "DejaVu Sans",  # ships with matplotlib, so the PDF looks the same everywhere (also in a browser)
    "pdf.fonttype": 42,  # TrueType: text in the PDF stays selectable and searchable
    "axes.unicode_minus": True,
    "text.parse_math": False,  # file names may contain "$"
    "svg.fonttype": "none",
}


def require_matplotlib() -> None:
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the installation
        raise ImportError('figures and the PDF report need matplotlib: pip install "gamma-analyzer[pdf]"') from exc


# -- curves -------------------------------------------------------------------------------------------------------
@dataclass
class PairCurves:
    """Everything a comparison figure shows, on the axes of the gamma analysis."""

    profile: bool
    x_label: str  # "Position (mm)" or "Depth (mm)"
    norm_label: str  # "CAX" or "Dmax"
    reference_x: np.ndarray
    reference_y: np.ndarray
    measured_x: np.ndarray
    measured_y: np.ndarray
    x: np.ndarray  # reference positions (gamma grid)
    measured_on_x: np.ndarray  # the measurement interpolated at x (NaN outside its range)
    dose_difference: np.ndarray  # % of the normalisation value, NaN outside the measured range
    gamma: np.ndarray  # NaN outside the measured range
    evaluated: np.ndarray  # bool: counts in the pass rate (inside the range and above the threshold)
    region: np.ndarray  # region name of each reference point
    criteria: GammaCriteria
    centred: bool

    @property
    def failing(self) -> np.ndarray:
        return self.evaluated & (np.nan_to_num(self.gamma, nan=0.0) > 1.0 + PASS_EPS)


def pair_curves(c: Comparison) -> PairCurves:
    ra, ma, g = c.reference_analysis, c.measured_analysis, c.gamma
    if isinstance(ra, ProfileAnalysis):
        rx, ry, mx, my = ra.x, ra.p, ma.x, ma.p
        sr, sm = c.shifts if c.shifts else (0.0, 0.0)
        rx, mx = rx - sr, mx - sm
        profile, norm = True, "CAX"
        x_label = "Position from the field centre (mm)" if c.shifts else "Position (mm)"
        region = ra.region_of(g.x + sr)
    else:
        rx, ry, mx, my = ra.z, ra.p, ma.z, ma.p
        profile, norm, x_label = False, "Dmax", "Depth (mm)"
        region = ra.region_of(g.x)
    return PairCurves(profile=profile, x_label=x_label, norm_label=norm, reference_x=np.asarray(rx, float),
                      reference_y=np.asarray(ry, float), measured_x=np.asarray(mx, float),
                      measured_y=np.asarray(my, float), x=g.x, measured_on_x=g.reference + g.dose_difference,
                      dose_difference=g.dose_difference, gamma=g.gamma, evaluated=g.evaluated,
                      region=np.asarray(region, dtype=object), criteria=g.criteria, centred=bool(c.shifts))


@dataclass
class Marker:
    """A labelled key point of one curve (an inflection point, dmax, R50...)."""

    x: float
    y: float
    label: str


def key_points(a: ProfileAnalysis | DepthDoseAnalysis) -> list[Marker]:
    """The few points worth labelling on a single curve."""
    out: list[Marker] = []

    def add(xkey: str, ykey: str | None, y: float | None, name: str, unit: str = "mm") -> None:
        xv = a.get(xkey)
        yv = a.get(ykey) if ykey else y
        if xv is not None and yv is not None:
            out.append(Marker(float(xv), float(yv), f"{name} {xv:.1f} {unit}"))

    if isinstance(a, ProfileAnalysis):
        if a.beam == "fff":
            add("ip_left", "rdv_left", None, "IPL")
            add("ip_right", "rdv_right", None, "IPR")
        else:
            w, c = a.get("width50"), a.get("centre50")
            if w is not None and c is not None:
                out.append(Marker(c - w / 2, 50.0, f"50 % {c - w / 2:.1f} mm"))
                out.append(Marker(c + w / 2, 50.0, f"50 % {c + w / 2:.1f} mm"))
    else:
        out.append(Marker(a.dmax.depth, 100.0, f"dmax {a.dmax.depth:.1f} mm"))
        if a.beam == "electron":
            add("r50", None, 50.0, "R50")
            add("rp", None, 0.0, "Rp")
        else:
            pdd10 = a.get("pdd100")
            if pdd10 is not None:
                out.append(Marker(100.0, pdd10, f"PDD10 {pdd10:.1f} %"))
    return out


def norm_phrase(norm: str) -> str:
    """'the CAX' but plain 'Dmax' in titles such as 'normalised to Dmax'."""
    return "the CAX" if norm == "CAX" else norm


def curve_of(a: ProfileAnalysis | DepthDoseAnalysis) -> tuple[np.ndarray, np.ndarray, str, str]:
    if isinstance(a, ProfileAnalysis):
        return a.x, a.p, "Position (mm)", "CAX"
    return a.z, a.p, "Depth (mm)", "Dmax"


# -- matplotlib ---------------------------------------------------------------------------------------------------
class Page:
    """Millimetre coordinates (from the top left corner) on a matplotlib figure."""

    def __init__(self, fig) -> None:
        self.fig = fig
        self.w_mm, self.h_mm = (float(v) * 25.4 for v in fig.get_size_inches())

    def rect(self, x: float, y_top: float, w: float, h: float) -> list[float]:
        return [x / self.w_mm, 1.0 - (y_top + h) / self.h_mm, w / self.w_mm, h / self.h_mm]

    def point(self, x: float, y: float) -> tuple[float, float]:
        return x / self.w_mm, 1.0 - y / self.h_mm


def _style_axes(ax, t: Theme, show_x: bool = True) -> None:
    ax.set_facecolor(t.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t.axis)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=t.ink2, labelsize=6.5, length=2.0, width=0.5)
    ax.grid(True, color=t.grid, linewidth=0.5, linestyle="-")
    ax.set_axisbelow(True)
    if not show_x:
        ax.tick_params(labelbottom=False)


def _panel_title(page: Page, x: float, y_top: float, text: str, t: Theme) -> None:
    page.fig.text(*page.point(x, y_top - 1.2), text, ha="left", va="bottom", fontsize=7.2, color=t.ink,
                  fontweight="bold")


def _ref_line(ax, y: float, label: str, t: Theme) -> None:
    ax.axhline(y, color=t.ink2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=2)
    ax.text(1.008, y, label, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.3,
            color=t.ink2, clip_on=False)


def _clipped(ax, x: np.ndarray, y: np.ndarray, lo: float, hi: float, color: str) -> None:
    """Values beyond the axis limits: a triangle on the limit."""
    over, under = y > hi, y < lo
    if over.any():
        ax.scatter(x[over], np.full(over.sum(), hi), marker="^", s=12, color=color, linewidths=0, clip_on=False,
                   zorder=5)
    if under.any():
        ax.scatter(x[under], np.full(under.sum(), lo), marker="v", s=12, color=color, linewidths=0, clip_on=False,
                   zorder=5)


def _date(scan) -> str:
    return f" ({scan.meta.measured:%Y-%m-%d})" if scan.meta.measured else ""


def draw_comparison(fig, box: tuple[float, float, float, float], c: Comparison, t: Theme = LIGHT) -> None:
    """Overlay, dose difference and gamma, stacked on a shared x axis inside ``box`` (x, y_top, w, h in mm)."""
    from matplotlib.lines import Line2D

    page = Page(fig)
    x0, y0, w, h = box
    pc = pair_curves(c)
    left, right, top, bottom = 13.0, 11.0, 5.5, 9.5
    gap = 8.0
    usable = h - top - bottom - 2 * gap
    h1, h2 = usable * 2.2 / 4.2, usable / 4.2
    pw = w - left - right
    ys = (y0 + top, y0 + top + h1 + gap, y0 + top + h1 + gap + h2 + gap)
    ax1 = fig.add_axes(page.rect(x0 + left, ys[0], pw, h1))
    ax2 = fig.add_axes(page.rect(x0 + left, ys[1], pw, h2), sharex=ax1)
    ax3 = fig.add_axes(page.rect(x0 + left, ys[2], pw, h2), sharex=ax1)
    for ax, show in ((ax1, False), (ax2, False), (ax3, True)):
        _style_axes(ax, t, show)

    # 1: the two curves
    ax1.plot(pc.reference_x, pc.reference_y, color=t.baseline, linewidth=1.2, solid_joinstyle="round", zorder=3)
    ax1.plot(pc.measured_x, pc.measured_y, color=t.measured, linewidth=1.2, solid_joinstyle="round", zorder=4)
    top_y = max(float(np.nanmax(pc.reference_y)), float(np.nanmax(pc.measured_y)))
    low_y = min(0.0, float(np.nanmin(pc.reference_y)), float(np.nanmin(pc.measured_y)))
    ax1.set_ylim(low_y, max(105.0, top_y + 4.0))
    ax1.set_ylabel(f"% of {pc.norm_label}", fontsize=6.8, color=t.ink2)
    handles = [Line2D([], [], color=t.baseline, linewidth=1.6), Line2D([], [], color=t.measured, linewidth=1.6)]
    ax1.legend(handles, [f"Baseline{_date(c.reference)}", f"Measured{_date(c.measured)}"], loc="lower right",
               bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=6.8, labelcolor=t.ink2, handlelength=2.0,
               borderaxespad=0.15, columnspacing=1.4)
    kind = "Profiles" if pc.profile else "Depth doses"
    _panel_title(page, x0 + left, ys[0], f"{kind}, normalised to {norm_phrase(pc.norm_label)}", t)

    # 2: dose difference
    crit = pc.criteria
    dd = pc.dose_difference
    finite = np.isfinite(dd)
    ev = pc.evaluated & finite
    peak = float(np.max(np.abs(dd[ev]))) if ev.any() else 1.0
    lim = min(max(1.15 * peak, 1.5 * crit.dose_pct, 1.0), 10.0)
    ax2.axhline(0.0, color=t.axis, linewidth=0.6, zorder=1)
    ax2.plot(pc.x[finite], np.clip(dd[finite], -lim, lim), color=t.pair_ink, linewidth=1.0, zorder=3)
    _clipped(ax2, pc.x[finite], dd[finite], -lim, lim, t.pair_ink)
    ax2.set_ylim(-lim, lim)
    if not crit.local:
        _ref_line(ax2, crit.dose_pct, f"+{crit.dose_pct:g} %", t)
        _ref_line(ax2, -crit.dose_pct, f"\u2212{crit.dose_pct:g} %", t)
    ax2.set_ylabel("%", fontsize=6.8, color=t.ink2)
    _panel_title(page, x0 + left, ys[1], f"Dose difference, measured \u2212 baseline (% of {pc.norm_label})", t)

    # 3: gamma
    gam = np.where(pc.evaluated, pc.gamma, np.nan)
    gmax = float(np.nanmax(gam)) if np.isfinite(gam).any() else 0.0
    ytop = max(1.5, min(1.1 * gmax, 3.0))
    ax3.plot(pc.x, np.clip(gam, 0.0, ytop), color=t.pair_ink, linewidth=1.0, zorder=3)
    _clipped(ax3, pc.x[pc.evaluated], np.nan_to_num(gam[pc.evaluated]), 0.0, ytop, t.fail)
    fail = pc.failing
    _ref_line(ax3, 1.0, "\u03b3 = 1", t)
    if fail.any():
        ax3.scatter(pc.x[fail], np.minimum(gam[fail], ytop), s=16, color=t.fail, edgecolors=t.surface,
                    linewidths=0.6, zorder=4, clip_on=False)
        dot = Line2D([], [], linestyle="none", marker="o", markersize=4.2, markerfacecolor=t.fail,
                     markeredgecolor=t.surface)
        ax3.legend([dot], [f"\u03b3 > 1: fails ({int(fail.sum())} of {int(pc.evaluated.sum())} points)"],
                   loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=6.8, labelcolor=t.ink2,
                   handlelength=1.0, borderaxespad=0.15)
    ax3.set_ylim(0.0, ytop)
    ax3.set_xlabel(pc.x_label, fontsize=6.8, color=t.ink2)
    rate = c.gamma.pass_rate
    _panel_title(page, x0 + left, ys[2], f"Gamma, {crit.label}: "
                 + ("no points evaluated" if rate is None else f"{rate:.1f} % pass"), t)
    xs = np.concatenate([pc.reference_x, pc.measured_x])
    ax1.set_xlim(float(np.nanmin(xs)), float(np.nanmax(xs)))


def draw_analysis(fig, box: tuple[float, float, float, float], a: ProfileAnalysis | DepthDoseAnalysis,
                  t: Theme = LIGHT) -> None:
    """One curve with its key points labelled, inside ``box`` (x, y_top, w, h in mm)."""
    page = Page(fig)
    x0, y0, w, h = box
    left, right, top, bottom = 13.0, 6.0, 5.5, 9.5
    ax = fig.add_axes(page.rect(x0 + left, y0 + top, w - left - right, h - top - bottom))
    _style_axes(ax, t)
    x, y, x_label, norm = curve_of(a)
    ax.plot(x, y, color=t.single, linewidth=1.2, solid_joinstyle="round", zorder=3)
    ax.set_ylim(min(0.0, float(np.nanmin(y))), max(105.0, float(np.nanmax(y)) + 6.0))
    ax.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    ax.set_xlabel(x_label, fontsize=6.8, color=t.ink2)
    ax.set_ylabel(f"% of {norm}", fontsize=6.8, color=t.ink2)
    span = float(np.nanmax(x) - np.nanmin(x)) or 1.0
    for m in key_points(a):
        ax.scatter([m.x], [m.y], s=18, color=t.single, edgecolors=t.surface, linewidths=0.7, zorder=4)
        right_half = (m.x - float(np.nanmin(x))) > 0.5 * span
        ax.annotate(m.label, (m.x, m.y), xytext=(-5 if right_half else 5, 4), textcoords="offset points",
                    ha="right" if right_half else "left", va="bottom", fontsize=6.3, color=t.ink)
    kind = "Profile" if isinstance(a, ProfileAnalysis) else "Depth dose"
    _panel_title(page, x0 + left, y0 + top, f"{kind}, normalised to {norm_phrase(norm)}", t)


def _figure(width_mm: float, height_mm: float, t: Theme):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width_mm / 25.4, height_mm / 25.4))
    fig.patch.set_facecolor(t.surface)
    return fig


def comparison_png(c: Comparison, t: Theme = LIGHT, width_mm: float = 180.0, height_mm: float = 125.0,
                   dpi: int = 200) -> bytes:
    """The comparison figure as a PNG image."""
    require_matplotlib()
    import matplotlib

    with matplotlib.rc_context(MPL_RC):
        fig = _figure(width_mm, height_mm, t)
        draw_comparison(fig, (2.0, 1.0, width_mm - 4.0, height_mm - 2.0), c, t)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor=t.surface)
    return buf.getvalue()


def analysis_png(a: ProfileAnalysis | DepthDoseAnalysis, t: Theme = LIGHT, width_mm: float = 180.0,
                 height_mm: float = 85.0, dpi: int = 200) -> bytes:
    """The single-curve figure as a PNG image."""
    require_matplotlib()
    import matplotlib

    with matplotlib.rc_context(MPL_RC):
        fig = _figure(width_mm, height_mm, t)
        draw_analysis(fig, (2.0, 1.0, width_mm - 4.0, height_mm - 2.0), a, t)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor=t.surface)
    return buf.getvalue()
