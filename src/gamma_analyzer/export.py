"""JSON and CSV output of analyses and comparisons."""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .compare import Comparison, check_limits
from .depthdose import DepthDoseAnalysis
from .gamma import GammaResult
from .model import Scan
from .profiles import ProfileAnalysis

DISCLAIMER = ("Not a medical device. Results support, and do not replace, the judgement of a qualified medical "
              "physicist.")


def _num(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def scan_info(scan: Scan) -> dict[str, Any]:
    m = scan.meta
    return {
        "file": scan.source,
        "scan": scan.index,
        "curve": scan.curve.value,
        "description": scan.describe(),
        "machine": m.machine,
        "modality": m.modality.value if m.modality else None,
        "energy": _num(m.energy),
        "fff": m.fff,
        "field_inplane_mm": _num(m.field_inplane_mm),
        "field_crossplane_mm": _num(m.field_crossplane_mm),
        "depth_mm": _num(m.depth_mm),
        "ssd_mm": _num(m.ssd_mm),
        "sad_mm": _num(m.sad_mm),
        "wedge_deg": _num(m.wedge_angle),
        "gantry_deg": _num(m.gantry_deg),
        "collimator_deg": _num(m.collimator_deg),
        "offaxis_mm": {"inplane": _num(m.offaxis_inplane_mm), "crossplane": _num(m.offaxis_crossplane_mm)},
        "field_centre_mm": {"inplane": _num(m.collimator_offset_inplane_mm),
                            "crossplane": _num(m.collimator_offset_crossplane_mm)},
        "scan_angle_deg": _num(m.scan_angle_deg),
        "diagonal": m.diagonal,
        "axis_direction": scan.axis_direction,
        "detector": m.detector,
        "detector_type": m.detector_type,
        "epom": m.epom,
        "processing": m.processing,
        "measured": m.measured.isoformat() if m.measured else None,
        "points": int(scan.positions.size),
        "range_mm": [_num(float(scan.positions.min())), _num(float(scan.positions.max()))],
    }


def analysis_dict(a: ProfileAnalysis | DepthDoseAnalysis) -> dict[str, Any]:
    out = {
        "scan": scan_info(a.scan),
        "beam": a.beam,
        "method": a.method,
        "values": [{"key": v.key, "label": v.label, "value": _num(v.value), "unit": v.unit, "group": v.group,
                    "note": v.note} for v in a.values.values()],
        "limits": [{"key": c.key, "value": _num(c.value), "limit": c.limit.text, "source": c.limit.source,
                    "condition": c.limit.condition, "passed": c.passed} for c in check_limits(a)],
        "warnings": list(a.warnings),
        "notes": list(a.notes),
    }
    if isinstance(a, ProfileAnalysis):
        out["normalisation"] = {"cax_value": _num(a.cax.value), "method": a.cax.method,
                                "fit_minus_interpolation_pct": _num(a.cax.difference_pct)}
    else:
        out["normalisation"] = {"dmax_mm": _num(a.dmax.depth), "method": a.dmax.method}
    return out


def gamma_dict(g: GammaResult) -> dict[str, Any]:
    c = g.criteria
    return {
        "criteria": {"dose_pct": c.dose_pct, "dta_mm": c.dta_mm, "local": c.local, "threshold_pct": c.threshold_pct,
                     "label": c.label},
        "pass_rate": _num(g.pass_rate),
        "points_evaluated": g.n_evaluated,
        "points_passed": g.n_pass,
        "points_outside_measured_range": g.n_outside,
        "gamma_mean": _num(g.mean),
        "gamma_median": _num(g.median),
        "gamma_p95": _num(g.p95),
        "gamma_max": _num(g.maximum),
        "max_dose_difference_pct": _num(g.max_dose_difference),
        "regions": {k: {"points": n, "pass_rate": _num(r)} for k, (n, r) in g.regions.items()},
        "failing_intervals_mm": [[_num(a), _num(b)] for a, b in g.failing_intervals],
    }


def comparison_dict(c: Comparison) -> dict[str, Any]:
    return {
        "verdict": c.verdict,
        "not_evaluated": [r.key for r in c.not_evaluated],
        "kind": c.kind,
        "reference": scan_info(c.reference),
        "measured": scan_info(c.measured),
        "method": c.reference_analysis.method,
        "percent_mode": c.options.percent_mode,
        "parameters": [{
            "key": r.key, "label": r.label, "unit": r.unit, "group": r.group,
            "reference": _num(r.reference), "measured": _num(r.measured), "difference": _num(r.difference),
            "relative_pct": _num(r.relative_pct), "deviation": _num(r.deviation), "deviation_unit": r.deviation_unit,
            "tolerance": r.tolerance.text if r.tolerance else None,
            "source": r.tolerance.source if r.tolerance else None, "status": r.status, "remark": r.remark,
        } for r in c.rows],
        "limits": [{"scan": k.scan, "key": k.key, "value": _num(k.value), "limit": k.limit.text,
                    "source": k.limit.source, "condition": k.limit.condition, "passed": k.passed} for k in c.limits],
        "gamma": gamma_dict(c.gamma),
        "gamma_action_level_pct": c.options.action_pass_rate,
        "gamma_other_criteria": [gamma_dict(g) for g in c.extra_gamma],
        "pairing_overridden": list(c.overridden),
        "setup_notes": list(c.setup_notes),
        "warnings": list(c.warnings),
        "reference_warnings": list(c.reference_analysis.warnings),
        "measured_warnings": list(c.measured_analysis.warnings),
        "centring_shifts_mm": None if c.shifts is None else [_num(s) for s in c.shifts],
    }


def document(kind: str, items: list[dict[str, Any]], inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "tool": "gamma-analyzer",
        "version": __version__,
        "created": datetime.now().isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "kind": kind,
        "inputs": inputs or {},
        "items": items,
    }


def write_json(doc: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")


def _csv(rows: Iterable[list[Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    for row in rows:
        w.writerow(row)
    return buf.getvalue()


def _g(v: float | None) -> str:
    return "" if v is None or not math.isfinite(v) else f"{v:.6g}"


def analysis_csv(analyses: Iterable[ProfileAnalysis | DepthDoseAnalysis]) -> str:
    """Every parameter of every analysis, one row each."""
    rows: list[list[Any]] = [["file", "scan", "description", "method", "key", "parameter", "value", "unit", "group",
                              "note"]]
    for a in analyses:
        for v in a.values.values():
            rows.append([a.scan.source, a.scan.index, a.scan.describe(), a.method, v.key, v.label, _g(v.value),
                         v.unit, v.group, v.note])
    return _csv(rows)


def comparison_csv(comparisons: Iterable[Comparison]) -> str:
    """Every parameter of every comparison with its deviation and tolerance, plus the gamma pass rate."""
    rows: list[list[Any]] = [["measured", "reference", "description", "key", "parameter", "unit", "reference_value",
                              "measured_value", "difference", "deviation", "deviation_unit", "tolerance", "status",
                              "source", "remark"]]
    for c in comparisons:
        for r in c.rows:
            rows.append([c.measured.label, c.reference.label, c.reference.describe(), r.key, r.label, r.unit,
                         _g(r.reference), _g(r.measured), _g(r.difference), _g(r.deviation), r.deviation_unit,
                         r.tolerance.text if r.tolerance else "", r.status,
                         r.tolerance.source if r.tolerance else "", r.remark])
        g = c.gamma
        rows.append([c.measured.label, c.reference.label, c.reference.describe(), "gamma_pass_rate",
                     f"Gamma pass rate ({g.criteria.label})", "%", "", _g(g.pass_rate), "", "", "",
                     f">= {c.options.action_pass_rate:g} %", "pass" if c.gamma_ok else "fail",
                     "local action level", ""])
    return _csv(rows)


def gamma_curve_csv(c: Comparison) -> str:
    """Point-by-point gamma, dose difference and region on the reference grid."""
    g = c.gamma
    regions = c.reference_analysis.region_of(g.x + (c.shifts[0] if c.shifts else 0.0))
    rows: list[list[Any]] = [["position_mm", "reference_pct", "dose_difference_pct", "gamma", "evaluated", "region"]]
    for x, d, dd, gv, ev, reg in zip(g.x, g.reference, g.dose_difference, g.gamma, g.evaluated, regions, strict=True):
        rows.append([f"{x:.4f}", f"{d:.5f}", "" if not np.isfinite(dd) else f"{dd:.5f}",
                     "" if not np.isfinite(gv) else f"{gv:.5f}", int(bool(ev)), reg])
    return _csv(rows)


def write_analysis_csv(analyses: Iterable[ProfileAnalysis | DepthDoseAnalysis], path: str | Path) -> None:
    Path(path).write_text(analysis_csv(analyses), encoding="utf-8", newline="")


def write_comparison_csv(comparisons: Iterable[Comparison], path: str | Path) -> None:
    Path(path).write_text(comparison_csv(comparisons), encoding="utf-8", newline="")


def write_gamma_curve_csv(c: Comparison, path: str | Path) -> None:
    """Point-by-point gamma, dose difference and region on the reference grid."""
    Path(path).write_text(gamma_curve_csv(c), encoding="utf-8", newline="")
