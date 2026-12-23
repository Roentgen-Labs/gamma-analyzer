"""The data behind the web app, without Streamlit: uploads, the set-up and tolerance editors, the pairing the user
chose, and the result tables. Kept apart from ``app.py`` so that it can be tested directly. Needs pandas (which
comes with Streamlit).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources

import pandas as pd

from .compare import Comparison, LimitCheck, Pairing, check_limits, pair_scans, setup_differences
from .model import Curve, Modality, Scan
from .protocols.aerb import KIND_LABELS, TOLERANCE_LABELS, ToleranceSet
from .report import findings, limit_text

ROLES = ("baseline", "measured")
STATUS_TEXT = {"pass": "\u2713 pass", "fail": "\u2717 FAIL", "incomplete": "\u26a0 INCOMPLETE",
               "missing": "\u26a0 missing", "info": "info", "n/a": "n/a"}
#: decimals by unit: 2 for mm and %, 3 for ratios such as PDD20,10
DIGITS = {"mm": 2, "%": 2, "%/mm": 2, "cm": 3, "": 3}
TOL_COL = "Tolerance \u00b1"


# -- inputs -------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Upload:
    name: str
    data: bytes

    @property
    def digest(self) -> str:
        return hashlib.sha1(self.data).hexdigest()[:16]


@dataclass
class Item:
    """One scan with the fingerprint that identifies its inputs (file content, set-up changes) for the caches."""

    id: str  # e.g. "b1.2": baseline file 1, scan 2; "m2.1": measurement file 2, scan 1
    scan: Scan
    fingerprint: str


def example_uploads() -> dict[str, list[Upload]]:
    """The synthetic example shipped with the package (tools/make_examples.py)."""
    root = resources.files("gamma_analyzer") / "examples"
    return {"baseline": [Upload("example_baseline.mcc", (root / "example_baseline.mcc").read_bytes())],
            "measured": [Upload("example_measurement.mcc", (root / "example_measurement.mcc").read_bytes())]}


# -- formatting ---------------------------------------------------------------------------------------------------
def fmt(v: float | None, digits: int = 2, signed: bool = False) -> str:
    if v is None or not math.isfinite(v):
        return "\u2013"
    if abs(v) < 0.5 * 10.0 ** -digits:
        v = 0.0  # no "-0.00"
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def fmtu(v: float | None, unit: str, signed: bool = False) -> str:
    """A value with the decimals that suit its unit."""
    return fmt(v, DIGITS.get(unit, 3), signed)


def digest(parts: Iterable) -> str:
    return hashlib.sha1("\n".join(map(str, parts)).encode()).hexdigest()[:12]


def scan_date(scan: Scan) -> str:
    return f"{scan.meta.measured:%Y-%m-%d}" if scan.meta.measured else "date not stated"


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v == ""


def _same(a, b) -> bool:
    if _blank(a) and _blank(b):
        return True
    if _blank(a) or _blank(b):
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    return str(a) == str(b)


# -- set-up table (for files that do not state the set-up) -------------------------------------------------------
LENGTH_COLS = {"Field in-plane (mm)": "field_inplane_mm", "Field cross-plane (mm)": "field_crossplane_mm",
               "Depth (mm)": "depth_mm", "SSD (mm)": "ssd_mm"}
SWAP_COL = "Swap left/right"
SETUP_COLS = ["Curve", "Modality", "Energy", "FFF", *LENGTH_COLS, SWAP_COL]


def setup_frame(items: Sequence[tuple[str, Item]]) -> pd.DataFrame:
    """One row per scan with its set-up as read from the file, indexed by item id."""
    rows = []
    for role, it in items:
        m = it.scan.meta
        rows.append({"id": it.id, "Role": "baseline" if role == "baseline" else "measurement", "Scan": it.scan.label,
                     "Curve": it.scan.curve.value, "Modality": m.modality.value if m.modality else None,
                     "Energy": m.energy, "FFF": None if m.fff is None else ("yes" if m.fff else "no"),
                     "Field in-plane (mm)": m.field_inplane_mm, "Field cross-plane (mm)": m.field_crossplane_mm,
                     "Depth (mm)": m.depth_mm, "SSD (mm)": m.ssd_mm, SWAP_COL: False})
    return pd.DataFrame(rows).set_index("id")


def apply_setup(it: Item, original: Mapping, edited: Mapping) -> Item:
    """The item with the set-up values the user changed; each change is listed in the scan's warnings."""
    changes: dict = {}
    curve = None
    said = []
    swap = bool(edited[SWAP_COL]) if not _blank(edited[SWAP_COL]) else False
    for col in SETUP_COLS:
        a, b = original[col], edited[col]
        if col == SWAP_COL or _same(a, b):
            continue
        said.append(f"{col.split(' (')[0].lower()} {'' if _blank(b) else b} (file: {'not stated' if _blank(a) else a})")
        if col == "Curve":
            curve = None if _blank(b) else Curve(b)
        elif col == "Modality":
            changes["modality"] = None if _blank(b) else Modality(b)
        elif col == "FFF":
            changes["fff"] = None if _blank(b) else b == "yes"
        else:
            changes["energy" if col == "Energy" else LENGTH_COLS[col]] = None if _blank(b) else float(b)
    scan = it.scan.with_meta(**changes) if changes else it.scan.with_curve(it.scan.curve)
    if curve is not None:
        scan = scan.with_curve(curve)
    if swap and scan.curve.is_profile:
        scan = scan.mirrored(relabel=False)
        said.append("left and right exchanged")
    if not said:
        return it
    scan.warnings.append("set in the app: " + "; ".join(said))
    return Item(it.id, scan, it.fingerprint + "|" + json.dumps(said))


def fill_beam(it: Item, beam: str) -> Item:
    """The item with the beam type ("auto": left open) that was chosen for scans whose file does not state it."""
    scan = it.scan if beam == "auto" else it.scan.with_beam(beam)
    if scan is it.scan:
        return it
    scan.warnings.append(f"set in the app: beam type {'FFF' if beam == 'fff' else beam} (file: not stated)")
    return Item(it.id, scan, f"{it.fingerprint}|beam={beam}")


# -- tolerance table ----------------------------------------------------------------------------------------------
def tolerance_frame(percent_mode: str) -> pd.DataFrame:
    """The built-in tolerances, one row each, for the editor."""
    rows = []
    for kind, tols in ToleranceSet().by_kind.items():
        for t in tols:
            unit = {"mm": "mm", "rel": "% (relative)"}.get(
                t.kind, "% (relative)" if percent_mode == "relative" else "% (points)")
            rows.append({"kind": kind, "key": t.key, "Applies to": KIND_LABELS.get(kind, kind),
                         "Parameter": TOLERANCE_LABELS.get(t.key, t.key), TOL_COL: t.limit, "Unit": unit,
                         "Source": t.source})
    return pd.DataFrame(rows)


def tolerance_set(original: pd.DataFrame, edited: pd.DataFrame) -> tuple[ToleranceSet, list[str]]:
    """The tolerance set with the user's values (a cleared value removes the tolerance) and the changes in words."""
    ts = ToleranceSet()
    for (_, a), (_, b) in zip(original.iterrows(), edited.iterrows(), strict=True):
        if not _same(a[TOL_COL], b[TOL_COL]):
            ts = ts.with_override(a["kind"], a["key"], None if _blank(b[TOL_COL]) else float(b[TOL_COL]))
    return ts, ts.changes()


# -- pairing chosen by the user -----------------------------------------------------------------------------------
@dataclass
class PairChoice:
    baseline: str = "automatic"  # "automatic", "none" or the id of a baseline item
    force: bool = False  # compare even though the set-up differs


@dataclass
class PairPlan:
    pairs: list[tuple[Item, Item, bool, list[str]]] = field(default_factory=list)  # (measured, baseline, force, notes)
    unpaired: list[Pairing] = field(default_factory=list)
    table: list[tuple[str, str, str]] = field(default_factory=list)  # (measurement, baseline, how it was paired)


def resolve_pairs(baseline: Sequence[Item], measured: Sequence[Item],
                  choices: Mapping[str, PairChoice] | None = None) -> PairPlan:
    """Pair every measurement with a baseline: automatically (same set-up), or as the user chose. A chosen pair
    whose set-up differs is compared only with ``force``; otherwise it is reported as not compared."""
    choices = choices or {}
    by_scan = {id(it.scan): it for it in baseline}
    by_id = {it.id: it for it in baseline}
    auto = {id(p.measured): p for p in pair_scans([it.scan for it in baseline], [it.scan for it in measured])}
    plan = PairPlan()
    for it in measured:
        choice = choices.get(it.id, PairChoice())
        if choice.baseline == "none":
            plan.unpaired.append(Pairing(it.scan, None, ["not compared (no baseline chosen)"]))
            plan.table.append((it.scan.label, "\u2013", "not compared"))
        elif choice.baseline == "automatic":
            p = auto[id(it.scan)]
            if p.reference is None:
                plan.unpaired.append(Pairing(it.scan, None, list(p.notes)))
                plan.table.append((it.scan.label, "\u2013", "; ".join(p.notes)))
            else:
                ref = by_scan[id(p.reference)]
                plan.pairs.append((it, ref, False, list(p.notes)))
                plan.table.append((it.scan.label, ref.scan.label, "automatic" + (f"; {p.notes[0]}" if p.notes else "")))
        else:
            ref = by_id[choice.baseline]
            blocking, _ = setup_differences(ref.scan, it.scan)
            if blocking and not choice.force:
                plan.unpaired.append(Pairing(it.scan, None, [f"not compared with {ref.scan.label}: the set-up "
                                                             f"differs ({'; '.join(blocking)})"]))
                plan.table.append((it.scan.label, ref.scan.label, "set-up differs: " + "; ".join(blocking)
                                   + " (tick 'Compare anyway' to compare)"))
            else:
                plan.pairs.append((it, ref, choice.force, ["baseline chosen by the user"]))
                plan.table.append((it.scan.label, ref.scan.label,
                                   "chosen" + (" (set-up differs, compared anyway)" if blocking else "")))
    return plan


# -- result tables ------------------------------------------------------------------------------------------------
def summary_frame(comparisons: Sequence[Comparison]) -> pd.DataFrame:
    return pd.DataFrame([{
        "#": n, "Result": STATUS_TEXT[c.verdict],
        "Measurement": c.measured.describe(), "\u03b3 pass (%)": c.gamma.pass_rate, "\u03b3 max": c.gamma.maximum,
        "Findings": "; ".join(findings(c)) or "none", "Files": f"{c.measured.label} vs {c.reference.label}"}
        for n, c in enumerate(comparisons, 1)])


def limits_summary(checks: Sequence[LimitCheck]) -> str:
    if not checks:
        return "none apply"
    outside, unknown = sum(k.passed is False for k in checks), sum(k.passed is None for k in checks)
    parts = [f"{outside} outside"] * bool(outside) + [f"{unknown} not measured"] * bool(unknown)
    return ("\u2717 " if outside else "\u26a0 ") + ", ".join(parts) if parts else "\u2713 all within"


def analysis_summary_frame(analyses: Sequence) -> pd.DataFrame:
    return pd.DataFrame([{
        "#": n, "AERB limits": limits_summary(check_limits(a)), "Scan": a.scan.describe(), "Method": a.method,
        "Warnings": "; ".join(a.warnings) or "none", "File": a.scan.label} for n, a in enumerate(analyses, 1)])


def parameter_frame(c: Comparison, with_tolerance: bool) -> pd.DataFrame:
    """The parameters with a tolerance (result next to the name, so it stays in view on a narrow screen), or the
    others."""
    rows = []
    for r in c.rows:
        if (r.tolerance is not None) != with_tolerance:
            continue
        if with_tolerance:
            unit = {"% rel.": "%"}.get(r.deviation_unit, r.deviation_unit)
            rows.append({"Parameter": r.label, "Result": STATUS_TEXT[r.status],
                         "Deviation": "\u2013" if r.deviation is None else f"{fmt(r.deviation, 2, True)} {unit}",
                         "Tolerance": r.tolerance.text.replace("+/-", "\u00b1"),
                         "Baseline": fmtu(r.reference, r.unit), "Measured": fmtu(r.measured, r.unit), "Unit": r.unit,
                         "Source": r.tolerance.source + (f"; {r.remark}" if r.remark else "")})
        else:
            rows.append({"Parameter": r.label, "Baseline": fmtu(r.reference, r.unit),
                         "Measured": fmtu(r.measured, r.unit), "Difference": fmtu(r.difference, r.unit, True),
                         "Unit": r.unit, "Note": r.remark})
    return pd.DataFrame(rows)


def gamma_frame(c: Comparison) -> pd.DataFrame:
    rows = []
    for i, g in enumerate([c.gamma, *c.extra_gamma]):
        row = {"Criteria": g.criteria.label,
               "Result": (STATUS_TEXT["pass"] if c.gamma_ok else STATUS_TEXT["fail"]) if i == 0 else "info",
               "Pass rate (%)": g.pass_rate}
        for name, (_n, rate) in g.regions.items():
            row[f"{name.capitalize()} (%)"] = rate
        row |= {"Mean \u03b3": g.mean, "Max \u03b3": g.maximum, "Points": g.n_evaluated}
        rows.append(row)
    return pd.DataFrame(rows)


def limits_frame(checks: Sequence[LimitCheck]) -> pd.DataFrame:
    rows = []
    for k in checks:
        result = "\u26a0 not measured" if k.passed is None else "\u2713 within" if k.passed else (
            "\u2717 OUTSIDE" if k.scan == "measured" else "! outside")
        rows.append({"Scan": "Baseline" if k.scan == "reference" else "Measured", "Parameter": k.label,
                     "Result": result, "Value": k.value, "AERB limit": limit_text(k.limit.text),
                     "Condition": k.limit.condition, "Source": k.limit.source})
    return pd.DataFrame(rows)


def values_frame(a) -> pd.DataFrame:
    return pd.DataFrame([{"Parameter": v.label, "Value": fmtu(v.value, v.unit), "Unit": v.unit,
                          "Protocol": v.group, "How": v.note} for v in a.values.values()])
