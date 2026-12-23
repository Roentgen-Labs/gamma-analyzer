"""PDF report of comparisons with the baseline, or of analyses of single scans (A4, drawn with matplotlib).

A comparison report has a summary page (set-up, overall result, one line per comparison, measurements without a
baseline, comments, signature boxes), then one section per comparison: the figure, the gamma table, the parameters
that have a tolerance, the other parameters, the AERB acceptance limits, and the warnings. Sections continue on
further pages as needed; every page carries the page number and the disclaimer. An analysis report has the same
structure for scans analysed on their own.

The table contents are built by plain functions (``parameter_rows``, ``gamma_rows``...), separate from drawing.
The font is DejaVu Sans, which ships with matplotlib, embedded as TrueType so the text stays searchable.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import lru_cache

import numpy as np

from . import __version__, aerb_form
from .compare import Comparison, LimitCheck, Pairing, Row, check_limits
from .depthdose import DepthDoseAnalysis
from .export import DISCLAIMER
from .gamma import GammaResult
from .plots import LIGHT, MPL_RC, Page, Theme, draw_analysis, draw_comparison, require_matplotlib
from .profiles import ProfileAnalysis

PT_MM = 25.4 / 72.0
MINUS = "\u2212"
EDGE_METHODS = {"hill": "Hill (4PL) fit, NCS-33", "cubic": "local cubic fit", "derivative": "maximum gradient"}


@dataclass
class ReportInfo:
    """What the report says about where and by whom the measurement was made."""

    title: str = "Beam data constancy check"
    institution: str = ""
    machine: str = ""  # empty: taken from the scans
    measured_by: str = ""
    reviewed_by: str = ""
    comments: str = ""
    logo: bytes | None = None  # PNG or JPEG
    created: datetime | None = None  # default: now


# -- table cells --------------------------------------------------------------------------------------------------
@dataclass
class Badge:
    """A status: a coloured dot followed by a word in ink (the colour never stands alone)."""

    status: str | None  # pass | fail | warn | None (no dot)
    text: str


@dataclass
class Sub:
    """A cell with a second, smaller line in the secondary ink."""

    main: str
    sub: str


Cell = str | Badge | Sub


@dataclass
class Col:
    title: str
    width: float  # mm
    align: str = "left"  # left | right


def num(v: float | None, digits: int = 2, signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "\u2013"
    if abs(v) < 0.5 * 10.0 ** -digits:
        v = 0.0  # no "-0.00"
    s = f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    return s.replace("-", MINUS)


def _digits(unit: str) -> int:
    return {"mm": 2, "%": 2, "%/mm": 2, "cm": 3, "": 3}.get(unit, 3)


def _tol_text(row: Row) -> str:
    return row.tolerance.text.replace("+/-", "\u00b1") if row.tolerance else ""


def limit_text(text: str) -> str:
    """An acceptance-limit text with typographic signs: '-1 to 1' -> '−1 to 1', '<= 3' -> '≤ 3'."""
    return text.replace("<=", "\u2264").replace(">=", "\u2265").replace("-", MINUS)


def _status_badge(status: str) -> Badge:
    return {"pass": Badge("pass", "pass"), "fail": Badge("fail", "FAIL"), "missing": Badge("warn", "missing"),
            "info": Badge(None, "info")}.get(status, Badge(None, "n/a"))


def _deviation(row: Row) -> str:
    if row.deviation is None:
        return "\u2013"
    unit = {"mm": "mm", "% rel.": "%", "% pts": "% pts"}.get(row.deviation_unit, row.deviation_unit)
    return f"{num(row.deviation, 2, signed=True)} {unit}".strip()


# -- table contents -----------------------------------------------------------------------------------------------
def parameter_rows(c: Comparison) -> tuple[list[list[Cell]], list[list[Cell]]]:
    """(parameters with a tolerance, other parameters) of a comparison, ready for the tables."""
    checked: list[list[Cell]] = []
    other: list[list[Cell]] = []
    for r in c.rows:
        d = _digits(r.unit)
        if r.tolerance is not None:
            sub = r.tolerance.source + (f"; {r.remark}" if r.remark else "")
            checked.append([Sub(r.label, sub), r.unit, num(r.reference, d), num(r.measured, d), _deviation(r),
                            _tol_text(r), _status_badge(r.status)])
        else:
            label: Cell = Sub(r.label, r.remark) if r.remark else r.label
            other.append([label, r.unit, num(r.reference, d), num(r.measured, d),
                          num(r.difference, d, signed=True)])
    return checked, other


def region_names(*results: GammaResult) -> list[str]:
    names: list[str] = []
    for g in results:
        for k in g.regions:
            if k not in names:
                names.append(k)
    return names


def gamma_rows(c: Comparison) -> tuple[list[str], list[list[Cell]]]:
    """(region names, rows): the main gamma criterion first, then the others."""
    results = [c.gamma, *c.extra_gamma]
    regions = region_names(*results)
    rows: list[list[Cell]] = []
    for i, g in enumerate(results):
        reg = []
        for name in regions:
            n, rate = g.regions.get(name, (0, None))
            reg.append("\u2013" if rate is None else f"{num(rate, 1)} % ({n})")
        if i == 0:
            badge = Badge("pass" if c.gamma_ok else "fail", "pass" if c.gamma_ok else "FAIL")
            crit: Cell = Sub(g.criteria.label, f"action level \u2265 {c.options.action_pass_rate:g} % of points")
        else:
            badge, crit = Badge(None, "info"), g.criteria.label
        rate = "\u2013" if g.pass_rate is None else f"{num(g.pass_rate, 1)} %"
        rows.append([crit, rate, *reg, num(g.mean, 2), num(g.maximum, 2),
                     num(g.max_dose_difference, 2, signed=True), badge])
    return regions, rows


def limit_rows(checks: Sequence[LimitCheck], with_scan: bool = True) -> list[list[Cell]]:
    rows: list[list[Cell]] = []
    for k in checks:
        measured = k.scan == "measured"
        badge = Badge("warn", "not measured") if k.passed is None else Badge("pass", "within") if k.passed else (
            Badge("fail", "OUTSIDE") if measured else Badge("warn", "outside"))
        cells: list[Cell] = [Sub(k.label, k.limit.condition), num(k.value, 2), limit_text(k.limit.text),
                             k.limit.source, badge]
        if with_scan:
            cells.insert(0, "Measured" if measured else "Baseline")
        rows.append(cells)
    return rows


def verdict_badge(c: Comparison) -> Badge:
    return {"fail": Badge("fail", "FAIL"), "incomplete": Badge("warn", "INCOMPLETE")}.get(c.verdict, Badge("pass", "PASS"))


def overall_verdict(comparisons: Sequence[Comparison], not_compared: int = 0) -> tuple[str, str]:
    """(status, sentence) for a set of comparisons: the worst verdict counts. Measured scans that were not compared are
    named, so that a pass is not taken for them as well."""
    n = len(comparisons)
    failed, incomplete = (sum(c.verdict == v for c in comparisons) for v in ("fail", "incomplete"))
    rest = f"; {not_compared} scan{'s' * (not_compared != 1)} not compared" if not_compared else ""
    if failed:
        text = "the comparison is outside tolerance" if n == 1 else f"{failed} of {n} comparisons outside tolerance"
        return "fail", f"FAIL: {text}" + (f", {incomplete} incomplete" if incomplete else "") + rest
    if incomplete:
        text = "" if n == 1 else f"in {incomplete} of {n} comparisons "
        return "warn", f"INCOMPLETE: {text}a parameter could not be evaluated" + rest
    return "pass", "PASS: " + ("the comparison is" if n == 1 else f"all {n} comparisons") + " within tolerance" + rest


def findings(c: Comparison) -> list[str]:
    """Why a comparison does not pass, in words (empty when it passes)."""
    out = [f"{r.label}: {_deviation(r)} (tolerance {_tol_text(r)})" for r in c.failures]
    out += [f"{k.label} {num(k.value, 2)} outside the AERB limit {limit_text(k.limit.text)}"
            for k in c.limit_failures]
    if not c.gamma_ok:
        rate = c.gamma.pass_rate
        out.append(f"gamma {c.gamma.criteria.short}: " + ("no points evaluated" if rate is None else
                                                          f"{num(rate, 1)} % < {c.options.action_pass_rate:g} %"))
    return out + ([c.missing] if c.missing else [])


def summary_rows(comparisons: Sequence[Comparison]) -> list[list[Cell]]:
    rows: list[list[Cell]] = []
    for n, c in enumerate(comparisons, 1):
        g = c.gamma
        rate = "\u2013" if g.pass_rate is None else f"{num(g.pass_rate, 1)} %"
        rows.append([str(n), Sub(c.measured.describe(), f"{c.measured.label}  vs baseline  {c.reference.label}"),
                     rate, num(g.maximum, 2), "; ".join(findings(c)) or "none",
                     verdict_badge(c) if c.verdict != "pass" else Badge("pass", "pass")])
    return rows


def _dates(scans) -> str:
    days = sorted({s.meta.measured.date() for s in scans if s.meta.measured is not None})
    if not days:
        return "not stated in the files"
    return f"{days[0]:%Y-%m-%d}" if len(days) == 1 else f"{days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}"


def _files(scans) -> str:
    return ", ".join(dict.fromkeys(s.source or "(no name)" for s in scans))


def _machines(scans, info: ReportInfo) -> str:
    if info.machine:
        return info.machine
    names = list(dict.fromkeys(s.meta.machine for s in scans if s.meta.machine))
    return ", ".join(names) if names else "not stated"


# -- layout -------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _font(bold: bool):
    from matplotlib.font_manager import FontProperties

    return FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal", size=10)


@lru_cache(maxsize=1)
def _ttp():
    from matplotlib.textpath import TextToPath

    return TextToPath()


@lru_cache(maxsize=50_000)
def _width10(s: str, bold: bool) -> float:
    return float(_ttp().get_text_width_height_descent(s, _font(bold), ismath=False)[0])


def text_width_mm(s: str, size: float, bold: bool = False) -> float:
    """Width of a string in DejaVu Sans at ``size`` points, in mm."""
    return _width10(s, bold) * size / 10.0 * PT_MM if s else 0.0


def wrap(text: str, width_mm: float, size: float, bold: bool = False) -> list[str]:
    """Greedy word wrap to a width; words longer than the width are broken."""
    space = text_width_mm(" ", size, bold)
    lines: list[str] = []
    for para in str(text).split("\n"):
        line, used = "", 0.0
        for word in para.split(" "):
            w = text_width_mm(word, size, bold)
            while w > width_mm and len(word) > 1:  # break a long word
                if line:
                    lines.append(line)
                    line, used = "", 0.0
                cut = len(word)
                while cut > 1 and text_width_mm(word[:cut], size, bold) > width_mm:
                    cut -= 1
                lines.append(word[:cut])
                word = word[cut:]
                w = text_width_mm(word, size, bold)
            if not line:
                line, used = word, w
            elif used + space + w <= width_mm:
                line, used = f"{line} {word}", used + space + w
            else:
                lines.append(line)
                line, used = word, w
        lines.append(line)
    return [ln.rstrip(" ") for ln in lines]  # no trailing space from a space at the end of the text


class Doc:
    """A4 pages with a cursor: text, wrapped paragraphs, tables and figures flow onto new pages."""

    W, H = 210.0, 297.0
    LEFT = RIGHT = 15.0
    TOP, BOTTOM = 17.0, 15.0

    def __init__(self, info: ReportInfo, theme: Theme = LIGHT) -> None:
        self.info, self.t = info, theme
        self.created = info.created or datetime.now()
        self.pages: list = []
        self.section = ""
        self.new_page(continued=False)

    # page and cursor
    @property
    def width(self) -> float:
        return self.W - self.LEFT - self.RIGHT

    @property
    def bottom(self) -> float:
        return self.H - self.BOTTOM

    def new_page(self, continued: bool = True) -> None:
        from matplotlib.figure import Figure

        fig = Figure(figsize=(self.W / 25.4, self.H / 25.4))
        fig.patch.set_facecolor(self.t.surface)
        self.pages.append(fig)
        self.fig, self.page, self.y = fig, Page(fig), self.TOP
        if continued and self.section:
            self.line(self.LEFT, self.y, f"{self.section} (continued)", 8.0, bold=True, color=self.t.ink2)
            self.y += 6.0

    def need(self, h: float) -> None:
        if self.y + h > self.bottom + 1e-6:
            self.new_page()

    # drawing primitives (mm from the top left corner; y is the top of the line box)
    def line(self, x: float, y: float, s: str, size: float, bold: bool = False, color: str | None = None,
             ha: str = "left") -> None:
        self.fig.text(*self.page.point(x, y + 0.74 * size * PT_MM), s, fontsize=size, ha=ha, va="baseline",
                      fontweight="bold" if bold else "normal", color=color or self.t.ink)

    def rule(self, x0: float, x1: float, y: float, color: str | None = None, width: float = 0.5) -> None:
        from matplotlib.lines import Line2D

        (a, b), (c, d) = self.page.point(x0, y), self.page.point(x1, y)
        self.fig.add_artist(Line2D([a, c], [b, d], transform=self.fig.transFigure, color=color or self.t.grid,
                                   linewidth=width))

    def vrule(self, x: float, y0: float, y1: float, color: str, width: float) -> None:
        from matplotlib.lines import Line2D

        (a, b), (c, d) = self.page.point(x, y0), self.page.point(x, y1)
        self.fig.add_artist(Line2D([a, c], [b, d], transform=self.fig.transFigure, color=color, linewidth=width))

    def dot(self, x: float, y: float, status: str, size: float = 4.6) -> None:
        from matplotlib.lines import Line2D

        color = {"pass": self.t.good, "fail": self.t.fail, "warn": self.t.warn}[status]
        px, py = self.page.point(x, y)
        self.fig.add_artist(Line2D([px], [py], transform=self.fig.transFigure, marker="o", markersize=size,
                                   markerfacecolor=color, markeredgecolor=self.t.surface, markeredgewidth=0.6,
                                   linestyle="none"))

    def badge(self, x: float, y: float, b: Badge, size: float, ha: str = "left") -> None:
        """A badge whose line box starts at (x, y); ``ha='right'`` ends it at x."""
        bold = b.status == "fail"
        dot_w = 1.6 * size * PT_MM if b.status else 0.0
        w = dot_w + text_width_mm(b.text, size, bold)
        x0 = x - w if ha == "right" else x
        if b.status:
            self.dot(x0 + 0.55 * size * PT_MM, y + 0.48 * size * PT_MM, b.status, size=0.62 * size)
        self.line(x0 + dot_w, y, b.text, size, bold=bold, color=self.t.ink if b.status else self.t.ink2)

    # flowing blocks
    def space(self, h: float) -> None:
        self.y += h

    def heading(self, text: str, size: float = 10.0, before: float = 3.5) -> None:
        self.need(before + 2 * size * PT_MM + 12.0)  # keep a heading with what follows
        self.y += before
        for ln in wrap(text, self.width, size, bold=True):
            self.line(self.LEFT, self.y, ln, size, bold=True)
            self.y += 1.3 * size * PT_MM
        self.y += 1.2

    def paragraph(self, text: str, size: float = 8.0, color: str | None = None, indent: float = 0.0,
                  bullet: str = "", after: float = 1.2) -> None:
        lh = 1.3 * size * PT_MM
        bw = text_width_mm(bullet + " ", size) if bullet else 0.0
        for i, ln in enumerate(wrap(text, self.width - indent - bw, size)):
            self.need(lh)
            if bullet and i == 0:
                self.line(self.LEFT + indent, self.y, bullet, size, color=color or self.t.ink)
            self.line(self.LEFT + indent + bw, self.y, ln, size, color=color or self.t.ink)
            self.y += lh
        self.y += after

    def bullets(self, items: Sequence[str], size: float = 7.6, color: str | None = None) -> None:
        for it in items:
            self.paragraph(it, size=size, color=color, bullet="\u2022", after=0.5)
        self.y += 0.8

    def key_values(self, items: Sequence[tuple[str, str]], label_w: float = 34.0, size: float = 7.8) -> None:
        lh = 1.3 * size * PT_MM
        for label, value in items:
            lines = wrap(value, self.width - label_w, size)
            self.need(len(lines) * lh + 0.8)
            self.line(self.LEFT, self.y, label, size, color=self.t.ink2)
            for ln in lines:
                self.line(self.LEFT + label_w, self.y, ln, size)
                self.y += lh
            self.y += 0.8

    def table(self, cols: Sequence[Col], rows: Sequence[Sequence[Cell]], size: float = 6.9) -> None:
        pad_x, pad_y = 1.0, 0.8
        lh = 1.27 * size * PT_MM
        sub_size = size - 0.9
        sub_lh = 1.27 * sub_size * PT_MM

        def layout(cell: Cell, col: Col, bold: bool = False) -> tuple[list[str], list[str], float]:
            inner = col.width - 2 * pad_x
            if isinstance(cell, Sub):
                main = wrap(cell.main, inner, size, bold)
                sub = wrap(cell.sub, inner, sub_size) if cell.sub else []
                return main, sub, len(main) * lh + len(sub) * sub_lh
            if isinstance(cell, Badge):
                return [cell.text], [], lh
            main = wrap(str(cell), inner, size, bold)
            return main, [], len(main) * lh

        head = [layout(c.title, c, bold=True) for c in cols]
        head_h = max(h for _, _, h in head) + 2 * pad_y
        laid = [[layout(cell, col) for cell, col in zip(row, cols, strict=True)] for row in rows]
        heights = [max(h for _, _, h in r) + 2 * pad_y for r in laid]

        def draw_header() -> None:
            x = self.LEFT
            for col, (main, _, _) in zip(cols, head, strict=True):
                for i, ln in enumerate(main):
                    xx, ha = (x + col.width - pad_x, "right") if col.align == "right" else (x + pad_x, "left")
                    self.line(xx, self.y + pad_y + i * lh, ln, size, bold=True, color=self.t.ink2, ha=ha)
                x += col.width
            self.y += head_h
            self.rule(self.LEFT, self.LEFT + sum(c.width for c in cols), self.y, self.t.axis, 0.6)

        self.need(head_h + (heights[0] if heights else 0.0))
        draw_header()
        for row, cells, h in zip(rows, laid, heights, strict=True):
            if self.y + h > self.bottom + 1e-6:
                self.new_page()
                draw_header()
            x = self.LEFT
            for cell, col, (main, sub, _) in zip(row, cols, cells, strict=True):
                right = col.align == "right"
                xx, ha = (x + col.width - pad_x, "right") if right else (x + pad_x, "left")
                yy = self.y + pad_y
                if isinstance(cell, Badge):
                    self.badge(xx, yy, cell, size, ha=ha)
                else:
                    for ln in main:
                        self.line(xx, yy, ln, size, ha=ha)
                        yy += lh
                    for ln in sub:
                        self.line(xx, yy, ln, sub_size, color=self.t.ink2, ha=ha)
                        yy += sub_lh
                x += col.width
            self.y += h
            self.rule(self.LEFT, self.LEFT + sum(c.width for c in cols), self.y)
        self.y += 2.0

    def figure(self, height: float, draw: Callable[[object, tuple[float, float, float, float]], None]) -> None:
        self.need(height)
        draw(self.fig, (self.LEFT, self.y, self.width, height))
        self.y += height

    def image(self, data: bytes, x_right: float, y: float, max_w: float, max_h: float) -> None:
        """A PNG or JPEG image, at most max_w x max_h mm, its top right corner at (x_right, y)."""
        from PIL import Image

        img = Image.open(io.BytesIO(data))
        img.thumbnail((800, 800))
        arr = np.asarray(img.convert("RGBA"))
        ih, iw = arr.shape[:2]
        scale = min(max_w / iw, max_h / ih)
        w, h = iw * scale, ih * scale
        ax = self.fig.add_axes(self.page.rect(x_right - w, y, w, h))
        ax.imshow(arr, interpolation="lanczos")
        ax.set_axis_off()

    # running header, footer, output
    def finish(self, subject: str) -> bytes:
        from matplotlib.backends.backend_pdf import PdfPages

        n = len(self.pages)
        for i, fig in enumerate(self.pages, 1):
            self.fig, self.page = fig, Page(fig)
            if i > 1:
                left = self.info.title + (f" \u00b7 {self.info.institution}" if self.info.institution else "")
                self.line(self.LEFT, 8.5, left, 6.8, color=self.t.ink2)
                self.line(self.W - self.RIGHT, 8.5, f"{self.created:%Y-%m-%d %H:%M}", 6.8, color=self.t.ink2,
                          ha="right")
                self.rule(self.LEFT, self.W - self.RIGHT, 12.3, self.t.axis, 0.5)
            self.rule(self.LEFT, self.W - self.RIGHT, self.H - 11.0, self.t.axis, 0.5)
            self.line(self.LEFT, self.H - 9.6, DISCLAIMER, 6.2, color=self.t.ink2)
            self.line(self.W - self.RIGHT, self.H - 9.6, f"gamma-analyzer {__version__} \u00b7 page {i} of {n}",
                      6.2, color=self.t.ink2, ha="right")
        buf = io.BytesIO()
        # in UTC: matplotlib writes other offsets wrongly (UTC+5:30 becomes "+05'1800'", an invalid PDF date)
        stamp = self.created.astimezone(UTC)
        meta = {"Title": self.info.title, "Subject": subject, "Creator": f"gamma-analyzer {__version__}",
                "CreationDate": stamp, "ModDate": stamp}
        if self.info.institution:
            meta["Author"] = self.info.institution
        with PdfPages(buf, metadata=meta) as pdf:
            for fig in self.pages:
                pdf.savefig(fig, facecolor=self.t.surface)
        return buf.getvalue()


# -- report sections ----------------------------------------------------------------------------------------------
def _title_block(doc: Doc, subtitle: str) -> None:
    info = doc.info
    logo_w = 0.0
    if info.logo:
        try:
            doc.image(info.logo, doc.W - doc.RIGHT, 12.0, 45.0, 15.0)
            logo_w = 48.0
        except Exception:  # noqa: BLE001 - a bad logo must not stop the report
            subtitle += " (the logo could not be read as a PNG or JPEG image)"
    doc.y = 12.0
    width = doc.width - logo_w
    for ln in wrap(info.title, width, 15.0, bold=True):
        doc.line(doc.LEFT, doc.y, ln, 15.0, bold=True)
        doc.y += 15.0 * 1.25 * PT_MM
    if info.institution:
        for ln in wrap(info.institution, width, 9.5):
            doc.line(doc.LEFT, doc.y + 0.5, ln, 9.5)
            doc.y += 9.5 * 1.3 * PT_MM
    doc.line(doc.LEFT, doc.y + 0.8, subtitle, 8.0, color=doc.t.ink2)
    doc.y = max(doc.y + 6.0, 30.0)
    doc.rule(doc.LEFT, doc.W - doc.RIGHT, doc.y, doc.t.axis, 0.6)
    doc.y += 3.0


def _verdict_line(doc: Doc, status: str, text: str) -> None:
    doc.need(9.0)
    doc.space(1.0)
    doc.badge(doc.LEFT, doc.y, Badge(status, text), 10.5)
    doc.y += 7.0


def _signatures(doc: Doc, info: ReportInfo) -> None:
    doc.need(30.0)
    doc.space(4.0)
    half = doc.width / 2 - 4.0
    for k, (label, name) in enumerate((("Measured by", info.measured_by),
                                       ("Reviewed by (qualified medical physicist)", info.reviewed_by))):
        x = doc.LEFT + k * (half + 8.0)
        doc.line(x, doc.y, label, 7.6, color=doc.t.ink2)
        doc.line(x, doc.y + 4.2, name or "", 8.6)
        doc.rule(x, x + half, doc.y + 17.0, doc.t.ink2, 0.5)
        doc.line(x, doc.y + 18.0, "Signature and date", 6.6, color=doc.t.ink2)
    doc.y += 24.0


def _setup_items(comparisons: Sequence[Comparison], unpaired: Sequence[Pairing], info: ReportInfo
                 ) -> list[tuple[str, str]]:
    meas = [c.measured for c in comparisons] + [p.measured for p in unpaired]
    refs = [c.reference for c in comparisons]
    items = [("Machine", _machines(meas + refs, info)),
             ("Measured", f"{_dates(meas)}: {_files(meas)}")]
    if refs:
        items.append(("Baseline", f"{_dates(refs)}: {_files(refs)}"))
    if comparisons:
        o = comparisons[0].options
        items.append(("Gamma", f"{o.criteria.label}; action level \u2265 {o.action_pass_rate:g} % of points "
                               f"passing; also {', '.join(c.short for c in o.extra_criteria)} (information)"))
        pct = ("relative change, 100 (measured \u2212 baseline) / baseline" if o.percent_mode == "relative"
               else "percentage points, measured \u2212 baseline")
        changed = o.tolerances.changes()
        items.append(("Tolerances", f"AERB deviation from baseline (local defaults where AERB gives none); "
                                    f"percent tolerances as {pct}"
                      + (f". Changed locally: {'; '.join(changed)}" if changed else "")))
        items.append(("FFF edges", f"inflection points by {EDGE_METHODS.get(o.profile.edge_method, o.profile.edge_method)}"
                      + ("; profiles centred for gamma" if o.centre_profiles else "")))
    items.append(("Report", f"created {info.created:%Y-%m-%d %H:%M} with gamma-analyzer {__version__}"))
    return items


TABLE1_WIDTHS = (23.0, 19.0, 18.0, 17.0, 18.0, 17.0, 17.0, 17.0, 17.0, 17.0)


def _table1(doc: Doc, table: aerb_form.Table1, size: float = 6.6) -> None:
    """Table 1 of the AERB guideline, with its merged header cells and ruled lines."""
    pad, lh, sub_size = 0.9, 1.27 * size * PT_MM, size - 1.1
    sub_lh = 1.27 * sub_size * PT_MM
    ink = doc.t.ink2
    edges = [doc.LEFT + sum(TABLE1_WIDTHS[:i]) for i in range(len(TABLE1_WIDTHS) + 1)]

    def text(x0: float, x1: float, y: float, s: str, pt: float, step: float, **kw) -> float:
        for ln in wrap(s, x1 - x0 - 2 * pad, pt, bold=kw.get("bold", False)):
            doc.line((x0 + x1) / 2, y, ln, pt, ha="center", **kw)
            y += step
        return y

    def lines(i: int, s: str, pt: float) -> int:
        return len(wrap(s, TABLE1_WIDTHS[i] - 2 * pad, pt, bold=True)) if s else 0

    singles = [h for h in aerb_form.HEADER if not h[1]]
    head = max(lines(i, h[0], size) for i, h in enumerate(singles)) * lh + 2 * pad
    first = lh + 2 * pad
    heights = [max(lines(i, c.main + (" \u2717" if c.failed else ""), size) * lh + lines(i, c.sub, sub_size) * sub_lh
                   for i, c in enumerate(row)) + 2 * pad for row in table.rows]
    doc.need(head + sum(heights) + 6.0)
    top, y = doc.y, doc.y
    i = 0
    for title, below in aerb_form.HEADER:
        n = max(1, len(below))
        text(edges[i], edges[i + n], top + pad, title, size, lh, bold=True)
        if below:
            doc.rule(edges[i], edges[i + n], top + first, ink, 0.6)
            for k, s in enumerate(below):
                text(edges[i + k], edges[i + k + 1], top + first + pad, s, size, lh, bold=True)
        i += n
    doc.rule(edges[0], edges[-1], top, ink, 0.6)
    y = top + head
    doc.rule(edges[0], edges[-1], y, ink, 0.6)
    for row, h in zip(table.rows, heights, strict=True):
        for i, c in enumerate(row):
            yy = text(edges[i], edges[i + 1], y + pad, c.main + (" \u2717" if c.failed else ""), size, lh, bold=c.failed,
                      color=doc.t.fail if c.failed else doc.t.ink)
            if c.sub:
                text(edges[i], edges[i + 1], yy, c.sub, sub_size, sub_lh, color=doc.t.ink2)
        y += h
        doc.rule(edges[0], edges[-1], y, ink, 0.6)
    for i, x in enumerate(edges):  # the lines inside a merged header start below its title
        doc.vrule(x, top + first if i in (7, 9) else top, y, ink, 0.6)
    failed = any(c.failed for r in table.rows for c in r)
    doc.y = y + 0.8
    doc.paragraph(aerb_form.FOOTNOTE + ". L, R: distance left and right of the central axis"
                  + ("; \u2717 out of tolerance." if failed else "."), size=6.2, color=doc.t.ink2)


def _aerb_form(doc: Doc, a, baseline, table: aerb_form.Table1) -> None:
    doc.figure(78.0, lambda fig, box: aerb_form.draw_figures(fig, box, a, baseline, doc.t))
    doc.heading("AERB Table 1", 9.0, before=1.0)
    _table1(doc, table)


SUMMARY_COLS = (Col("#", 7.0), Col("Measurement", 63.0), Col("\u03b3 pass", 15.0, "right"),
                Col("\u03b3 max", 12.0, "right"), Col("Findings", 63.0), Col("Result", 20.0))
PARAM_COLS = (Col("Parameter", 70.0), Col("Unit", 11.0), Col("Baseline", 19.0, "right"),
              Col("Measured", 19.0, "right"), Col("Deviation", 22.0, "right"), Col("Tolerance", 19.0, "right"),
              Col("Result", 20.0))
OTHER_COLS = (Col("Parameter", 100.0), Col("Unit", 14.0), Col("Baseline", 22.0, "right"),
              Col("Measured", 22.0, "right"), Col("Difference", 22.0, "right"))
LIMIT_COLS = (Col("Scan", 17.0), Col("Parameter", 62.0), Col("Value", 17.0, "right"), Col("AERB limit", 20.0),
              Col("Source", 44.0), Col("Result", 20.0))


def _gamma_cols(regions: Sequence[str]) -> list[Col]:
    reg_w = 20.0
    fixed = 15.0 + 12.0 + 12.0 + 17.0 + 20.0
    crit_w = 180.0 - fixed - reg_w * len(regions)
    return [Col("Criteria", crit_w), Col("Pass rate", 15.0, "right"),
            *(Col(r.capitalize(), reg_w, "right") for r in regions), Col("Mean \u03b3", 12.0, "right"),
            Col("Max \u03b3", 12.0, "right"), Col("Max dose diff. (%)", 17.0, "right"), Col("Result", 20.0)]


def _comparison_section(doc: Doc, n: int, c: Comparison) -> None:
    title = f"{n}. {c.measured.describe()}"
    doc.section = title
    badge = verdict_badge(c)
    lines = wrap(title, doc.width - (38.0 if c.verdict == "incomplete" else 26.0), 11.0, bold=True)
    for i, ln in enumerate(lines):
        doc.line(doc.LEFT, doc.y, ln, 11.0, bold=True)
        if i == 0:
            doc.badge(doc.W - doc.RIGHT, doc.y + 0.3, badge, 10.0, ha="right")
        doc.y += 11.0 * 1.3 * PT_MM
    doc.y += 0.8
    ma, ra = c.measured_analysis, c.reference_analysis
    when = (lambda s: f", measured {s.meta.measured:%Y-%m-%d}" if s.meta.measured else "")
    doc.key_values([("Measured", f"{c.measured.label}{when(c.measured)}"),
                    ("Baseline", f"{c.reference.label}{when(c.reference)}"),
                    ("Method", ra.method)], label_w=20.0, size=7.4)
    if c.overridden:
        doc.paragraph("Compared although the set-up differs (pairing rule overridden): " + "; ".join(c.overridden),
                      size=7.4, after=1.0)
    doc.space(1.0)
    if aerb_form.is_fff(ra) and aerb_form.is_fff(ma):
        _aerb_form(doc, ma, ra, aerb_form.comparison_table1(c))
    elif getattr(ra, "beam", "") == "fff-small":
        doc.paragraph(aerb_form.SMALL_FIELD_NOTE + ".", size=7.4, after=1.0)
    doc.figure(118.0, lambda fig, box: draw_comparison(fig, box, c, doc.t))

    regions, grows = gamma_rows(c)
    doc.heading("Gamma analysis", 9.0, before=2.0)
    doc.table(_gamma_cols(regions), grows)

    checked, other = parameter_rows(c)
    if checked:
        doc.heading("Parameters with a tolerance", 9.0)
        doc.table(PARAM_COLS, checked)
    if c.limits:
        doc.heading("AERB acceptance limits", 9.0)
        doc.table(LIMIT_COLS, limit_rows(c.limits))
    if other:
        doc.heading("Other parameters (for information)", 9.0)
        doc.table(OTHER_COLS, other)
    notes = [*([c.missing[0].upper() + c.missing[1:]] if c.missing else []),
             *(f"Measured: {w}" for w in ma.warnings), *(f"Baseline: {w}" for w in ra.warnings),
             *c.warnings, *c.setup_notes]
    if notes:
        doc.heading("Warnings and set-up notes", 9.0)
        doc.bullets(notes)
    method_notes = list(dict.fromkeys([*ra.notes, *ma.notes]))
    if method_notes:
        doc.heading("Notes", 9.0)
        doc.bullets(method_notes)
    doc.section = ""


def comparison_report(comparisons: Sequence[Comparison], unpaired: Sequence[Pairing] = (),
                      info: ReportInfo | None = None) -> bytes:
    """PDF report of measurements compared with their baselines."""
    require_matplotlib()
    import matplotlib

    info = info or ReportInfo()
    info = replace(info, created=info.created or datetime.now())
    with matplotlib.rc_context(MPL_RC):
        doc = Doc(info)
        _title_block(doc, "Measurement compared with the commissioning baseline: AERB parameters and 1D gamma")
        doc.key_values(_setup_items(comparisons, unpaired, info))
        if comparisons:
            _verdict_line(doc, *overall_verdict(comparisons, len(unpaired)))
        else:
            _verdict_line(doc, "warn", "No measurement could be paired with a baseline")
        if comparisons:
            doc.heading("Results")
            doc.table(SUMMARY_COLS, summary_rows(comparisons))
        if unpaired:
            doc.heading("Measurements without a baseline (not compared)")
            doc.bullets([f"{p.measured.label}: {p.measured.describe()} \u2014 " + " ".join(p.notes) for p in unpaired])
        if info.comments:
            doc.heading("Comments")
            doc.paragraph(info.comments)
        _signatures(doc, info)
        for n, c in enumerate(comparisons, 1):
            doc.new_page(continued=False)
            _comparison_section(doc, n, c)
        return doc.finish("Comparison of linac beam scans with their baseline")


# -- analysis report ----------------------------------------------------------------------------------------------
VALUE_COLS = (Col("Parameter", 86.0), Col("Value", 22.0, "right"), Col("Unit", 14.0), Col("Protocol", 58.0))
SCAN_COLS = (Col("#", 7.0), Col("Scan", 80.0), Col("AERB limits", 25.0), Col("Warnings", 68.0))


def value_rows(a: ProfileAnalysis | DepthDoseAnalysis) -> list[list[Cell]]:
    rows: list[list[Cell]] = []
    for v in a.values.values():
        label: Cell = Sub(v.label, v.note) if v.note else v.label
        rows.append([label, num(v.value, _digits(v.unit)), v.unit, v.group])
    return rows


def _analysis_section(doc: Doc, n: int, a: ProfileAnalysis | DepthDoseAnalysis) -> None:
    title = f"{n}. {a.scan.describe()}"
    doc.section = title
    for ln in wrap(title, doc.width, 11.0, bold=True):
        doc.line(doc.LEFT, doc.y, ln, 11.0, bold=True)
        doc.y += 11.0 * 1.3 * PT_MM
    doc.y += 0.8
    when = f", measured {a.scan.meta.measured:%Y-%m-%d}" if a.scan.meta.measured else ""
    doc.key_values([("Scan", f"{a.scan.label}{when}"), ("Method", a.method)], label_w=20.0, size=7.4)
    doc.space(1.0)
    if aerb_form.is_fff(a):
        _aerb_form(doc, a, None, aerb_form.table1(a))
    else:
        if a.beam == "fff-small":
            doc.paragraph(aerb_form.SMALL_FIELD_NOTE + ".", size=7.4, after=1.0)
        doc.figure(85.0, lambda fig, box: draw_analysis(fig, box, a, doc.t))
    doc.heading("Parameters", 9.0, before=2.0)
    doc.table(VALUE_COLS, value_rows(a))
    checks = check_limits(a)
    if checks:
        doc.heading("AERB acceptance limits", 9.0)
        doc.table(LIMIT_COLS[1:], limit_rows(checks, with_scan=False))
    if a.warnings:
        doc.heading("Warnings", 9.0)
        doc.bullets(a.warnings)
    if a.notes:
        doc.heading("Notes", 9.0)
        doc.bullets(a.notes)
    doc.section = ""


def analysis_report(analyses: Sequence[ProfileAnalysis | DepthDoseAnalysis], info: ReportInfo | None = None
                    ) -> bytes:
    """PDF report of scans analysed on their own (no baseline)."""
    require_matplotlib()
    import matplotlib

    info = info or ReportInfo(title="Beam data analysis")
    info = replace(info, created=info.created or datetime.now())
    with matplotlib.rc_context(MPL_RC):
        doc = Doc(info)
        _title_block(doc, "Beam parameters by the AERB / IEC 60976 method for each beam")
        scans = [a.scan for a in analyses]
        doc.key_values([("Machine", _machines(scans, info)), ("Measured", f"{_dates(scans)}: {_files(scans)}"),
                        ("Report", f"created {info.created:%Y-%m-%d %H:%M} with gamma-analyzer {__version__}")])
        rows: list[list[Cell]] = []
        for n, a in enumerate(analyses, 1):
            checks = check_limits(a)
            bad, unknown = sum(k.passed is False for k in checks), sum(k.passed is None for k in checks)
            lim: Cell = (Badge(None, "none apply") if not checks else Badge("fail", f"{bad} OUTSIDE") if bad else
                         Badge("warn", f"{unknown} not measured") if unknown else Badge("pass", f"{len(checks)} within"))
            rows.append([str(n), Sub(a.scan.describe(), a.scan.label), lim, "; ".join(a.warnings) or "none"])
        doc.heading("Scans")
        doc.table(SCAN_COLS, rows)
        if info.comments:
            doc.heading("Comments")
            doc.paragraph(info.comments)
        _signatures(doc, info)
        for n, a in enumerate(analyses, 1):
            doc.new_page(continued=False)
            _analysis_section(doc, n, a)
        return doc.finish("Analysis of linac beam scans")
