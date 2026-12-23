"""Measurement against reference (baseline): pairing rule, parameter deviations, AERB checks and gamma.

Pairing rule (spec section 7): a measurement is compared only with a reference of the same curve type, modality,
energy, FFF flag, field size (+/-1 mm), depth (+/-0.5 mm), SSD (+/-1 mm), wedge, off-axis position and field centre
(+/-1 mm) and, for diagonals, direction (+/-2 deg). Anything else needs ``force=True``, and the overridden differences
are listed in the result.

Scans whose position axes run in opposite directions (stated by PTW files) are compared after mirroring the measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .depthdose import DepthDoseAnalysis, DepthDoseOptions, analyze_depth_dose
from .gamma import GammaCriteria, GammaResult, gamma_1d
from .model import Curve, Modality, Scan, ScanMeta
from .profiles import ProfileAnalysis, ProfileOptions, analyze_profile
from .protocols.aerb import TOLERANCE_LABELS, Limit, Tolerance, ToleranceSet, acceptance_limits, analysis_kind

PAIR_FIELD_MM = 1.0
PAIR_DEPTH_MM = 0.5
PAIR_SSD_MM = 1.0
PAIR_ENERGY = 0.05
PAIR_OFFAXIS_MM = 1.0
PAIR_ANGLE_DEG = 2.0
MIRROR_MIN_RMS_PCT = 0.3  # smaller differences say nothing about left and right
_REVERSED = ("GUN_TARGET", "RIGHT_LEFT")  # axis directions opposite to IEC 61217


class NotComparable(ValueError):
    """The two scans do not satisfy the pairing rule."""


@dataclass
class ComparisonOptions:
    criteria: GammaCriteria = field(default_factory=GammaCriteria)
    extra_criteria: tuple[GammaCriteria, ...] = (GammaCriteria(1.0, 1.0), GammaCriteria(3.0, 3.0))
    action_pass_rate: float = 95.0  # local policy (decision D3)
    percent_mode: str = "relative"  # decision D1: "relative" or "points"
    centre_profiles: bool = False  # gamma only: shift each profile by its own field centre
    profile: ProfileOptions = field(default_factory=ProfileOptions)
    depth_dose: DepthDoseOptions = field(default_factory=DepthDoseOptions)
    tolerances: ToleranceSet = field(default_factory=ToleranceSet)


@dataclass
class Row:
    key: str
    label: str
    unit: str
    group: str
    reference: float | None
    measured: float | None
    difference: float | None  # measured - reference, in ``unit``
    relative_pct: float | None  # 100 (measured - reference) / reference
    deviation: float | None  # in the unit of the tolerance
    deviation_unit: str
    tolerance: Tolerance | None
    status: str  # pass | fail | missing (tolerance, but a value could not be measured) | info | n/a
    remark: str = ""


@dataclass
class LimitCheck:
    scan: str  # "reference" or "measured"
    key: str
    label: str
    value: float | None
    limit: Limit
    passed: bool | None  # None: the limit applies to the scan, but the parameter could not be measured


@dataclass
class Comparison:
    reference: Scan
    measured: Scan
    reference_analysis: ProfileAnalysis | DepthDoseAnalysis
    measured_analysis: ProfileAnalysis | DepthDoseAnalysis
    kind: str
    rows: list[Row]
    limits: list[LimitCheck]
    gamma: GammaResult
    extra_gamma: list[GammaResult]
    options: ComparisonOptions
    overridden: list[str] = field(default_factory=list)  # pairing-rule differences accepted with force=True
    setup_notes: list[str] = field(default_factory=list)  # other set-up differences (detector, EPOM, date...)
    shifts: tuple[float, float] | None = None  # (reference, measured) centring shifts applied for gamma
    warnings: list[str] = field(default_factory=list)

    @property
    def failures(self) -> list[Row]:
        return [r for r in self.rows if r.status == "fail"]

    @property
    def limit_failures(self) -> list[LimitCheck]:
        return [c for c in self.limits if c.scan == "measured" and c.passed is False]

    @property
    def gamma_ok(self) -> bool:
        rate = self.gamma.pass_rate
        return rate is not None and rate >= self.options.action_pass_rate - 1e-9

    @property
    def not_evaluated(self) -> list[Row | LimitCheck]:
        """What could not be judged: parameters with a tolerance and no value in one of the scans or in both, and AERB limits
        without a measured value (parameters that the protocol does not define for this set-up do not count)."""
        rows = [r for r in self.rows if r.status == "missing"]
        known = {r.key for r in rows}
        return rows + [c for c in self.limits if c.scan == "measured" and c.passed is None and c.key not in known]

    @property
    def missing(self) -> str | None:
        """What was not evaluated, in words; None when nothing is missing."""
        items = self.not_evaluated
        if not items:
            return None
        rows = [r for r in items if isinstance(r, Row)]
        in_baseline = any(r.reference is None for r in rows)
        in_measurement = len(rows) < len(items) or any(r.measured is None for r in rows)
        where = " and ".join(name for name, gone in (("the baseline", in_baseline), ("the measurement", in_measurement)) if gone)
        return f"no value in {where} for: " + ", ".join(r.label for r in items)

    @property
    def verdict(self) -> str:
        """'fail' if a tolerance, an acceptance limit or the gamma action level is not met; 'incomplete' if none fails but
        a parameter with a tolerance or an AERB limit could not be measured; otherwise 'pass'."""
        if self.failures or self.limit_failures or not self.gamma_ok:
            return "fail"
        return "incomplete" if self.not_evaluated else "pass"


# -- axis directions ----------------------------------------------------------------------------------------------
def _signs(a: ScanMeta, b: ScanMeta) -> tuple[float, float]:
    """(in-plane, cross-plane) factors that bring lateral positions of ``b`` to the axis directions of ``a``."""
    out = []
    for da, db in ((a.inplane_axis, b.inplane_axis), (a.crossplane_axis, b.crossplane_axis)):
        out.append(-1.0 if da and db and (da in _REVERSED) != (db in _REVERSED) else 1.0)
    return out[0], out[1]


def _angle_between(a: ScanMeta, b: ScanMeta) -> float | None:
    """Angle in degrees (0-180) between the directions of two oblique scans; None when a direction is not stated."""
    if a.scan_angle_deg is None or b.scan_angle_deg is None:
        return None
    inplane, cross = _signs(a, b)
    ta, tb = np.radians(a.scan_angle_deg), np.radians(b.scan_angle_deg)
    cosine = np.cos(ta) * np.cos(tb) * cross + np.sin(ta) * np.sin(tb) * inplane
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def runs_opposite(ref: Scan, meas: Scan) -> bool:
    """True when the files state that the position axes of the two profiles run in opposite directions."""
    if ref.curve is not meas.curve or not ref.curve.is_profile:
        return False
    inplane, cross = _signs(ref.meta, meas.meta)
    if ref.curve is Curve.DIAGONAL:
        angle = _angle_between(ref.meta, meas.meta)
        return inplane < 0 and cross < 0 if angle is None else angle > 90.0
    return {Curve.INPLANE: inplane, Curve.CROSSPLANE: cross}.get(ref.curve, 1.0) < 0


def _direction_notes(ref: Scan, meas: Scan) -> list[str]:
    if not ref.curve.is_profile or ref.curve is not meas.curve:
        return []
    a, b = ref.axis_direction, meas.axis_direction
    if bool(a) != bool(b):
        return [f"the direction of the position axis is stated for only one scan ({a or b}): left and right could be exchanged"]
    if ref.curve is Curve.DIAGONAL and _angle_between(ref.meta, meas.meta) is None and not (
            ref.meta.diagonal and meas.meta.diagonal):
        return ["the direction of the diagonal is not stated for both scans: make sure that it is the same diagonal"]
    return []


def _looks_mirrored(ra: ProfileAnalysis, ma: ProfileAnalysis) -> str | None:
    """Warn when the measurement fits its reference clearly better with left and right exchanged."""
    if ra.width is None:
        return None
    limit = min(0.4 * ra.width, -ra.x[0], ra.x[-1], -ma.x[0], ma.x[-1])
    t = np.linspace(-limit, limit, 201)
    ref, direct, mirrored = np.interp(t, ra.x, ra.p), np.interp(t, ma.x, ma.p), np.interp(-t, ma.x, ma.p)
    as_is, swapped = (float(np.sqrt(np.mean((m - ref) ** 2))) for m in (direct, mirrored))
    if as_is < MIRROR_MIN_RMS_PCT or swapped > 0.5 * as_is:
        return None
    return (f"with left and right exchanged the measurement fits the reference better (mean difference {swapped:.2f} % "
            f"instead of {as_is:.2f} % in the field): either the two scans were stored in opposite directions (then exchange "
            "left and right of one of them), or the asymmetry of the beam has changed sides")


# -- pairing ------------------------------------------------------------------------------------------------------
def _applicator(m: ScanMeta) -> str | None:
    """PTW files name the electron applicator in the WEDGE entry."""
    return m.raw.get("WEDGE") if m.modality is Modality.ELECTRON else None


def setup_differences(ref: Scan, meas: Scan) -> tuple[list[str], list[str]]:
    """(blocking differences under the pairing rule, informative differences)."""
    blocking: list[str] = []
    info: list[str] = []
    a, b = ref.meta, meas.meta
    if ref.curve != meas.curve:
        blocking.append(f"curve type {ref.curve.label} vs {meas.curve.label}")

    def check(name: str, va, vb, tol: float, unit: str) -> None:
        if va is None and vb is None:
            info.append(f"{name} not stated in either file")
        elif va is None or vb is None:
            info.append(f"{name} stated for only one scan")
        elif abs(va - vb) > tol:
            blocking.append(f"{name} {va:g} vs {vb:g} {unit}".rstrip())

    if a.modality is not None and b.modality is not None and a.modality != b.modality:
        blocking.append(f"modality {a.modality.value} vs {b.modality.value}")
    elif a.modality is None or b.modality is None:
        info.append("modality not stated for " + ("both scans" if a.modality is None and b.modality is None
                                                  else "one scan"))
    check("energy", a.energy, b.energy, PAIR_ENERGY, "")
    if a.fff is not None and b.fff is not None and a.fff != b.fff:
        blocking.append(f"FFF {a.fff} vs {b.fff}")
    elif (a.fff is None) != (b.fff is None):
        info.append("FFF flag stated for only one scan")
    sizes = (a.field_inplane_mm, a.field_crossplane_mm), (b.field_inplane_mm, b.field_crossplane_mm)
    if None not in (*sizes[0], *sizes[1]) and all(abs(x - y) > PAIR_FIELD_MM for x, y in zip(*sizes, strict=True)):
        blocking.append(f"field {sizes[0][0]:g}x{sizes[0][1]:g} vs {sizes[1][0]:g}x{sizes[1][1]:g} mm")
    else:
        check("in-plane field", a.field_inplane_mm, b.field_inplane_mm, PAIR_FIELD_MM, "mm")
        check("cross-plane field", a.field_crossplane_mm, b.field_crossplane_mm, PAIR_FIELD_MM, "mm")
    if ref.curve.is_profile or meas.curve.is_profile:
        check("depth", a.depth_mm, b.depth_mm, PAIR_DEPTH_MM, "mm")
    check("SSD", a.ssd_mm, b.ssd_mm, PAIR_SSD_MM, "mm")
    if (a.wedge_angle or 0.0) != (b.wedge_angle or 0.0):
        blocking.append(f"wedge {a.wedge_angle or 0:g} vs {b.wedge_angle or 0:g} deg")
    signs = _signs(a, b)
    lateral = {"in-plane": (a.offaxis_inplane_mm, b.offaxis_inplane_mm * signs[0]),
               "cross-plane": (a.offaxis_crossplane_mm, b.offaxis_crossplane_mm * signs[1])}
    lateral.pop({Curve.INPLANE: "in-plane", Curve.CROSSPLANE: "cross-plane"}.get(ref.curve, ""), None)  # scanned axis
    for axis, (va, vb) in lateral.items():
        check(f"{axis} off-axis position", va, vb, PAIR_OFFAXIS_MM, "mm")
    check("in-plane field centre", a.collimator_offset_inplane_mm, b.collimator_offset_inplane_mm * signs[0],
          PAIR_OFFAXIS_MM, "mm")
    check("cross-plane field centre", a.collimator_offset_crossplane_mm, b.collimator_offset_crossplane_mm * signs[1],
          PAIR_OFFAXIS_MM, "mm")
    if ref.curve is Curve.DIAGONAL and meas.curve is Curve.DIAGONAL:
        angle = _angle_between(a, b)
        if angle is not None and min(angle, 180.0 - angle) > PAIR_ANGLE_DEG:
            blocking.append(f"direction of the diagonal {a.scan_angle_deg:.0f} vs {b.scan_angle_deg:.0f} deg")
        elif angle is None and a.diagonal and b.diagonal and a.diagonal != b.diagonal:
            blocking.append(f"diagonal {a.diagonal} vs {b.diagonal}")
    info += _direction_notes(ref, meas)
    for name, va, vb in (("gantry", a.gantry_deg, b.gantry_deg), ("collimator", a.collimator_deg, b.collimator_deg)):
        if va is not None and vb is not None and abs(va - vb) > 0.5:
            info.append(f"{name} angle differs: {va:g} vs {vb:g} deg")
    if (a.processing or "none") != (b.processing or "none"):
        info.append(f"scanner-software processing differs: {a.processing or 'none'} vs {b.processing or 'none'}")
    for name, va, vb in (("machine", a.machine, b.machine), ("detector", a.detector, b.detector),
                         ("detector type", a.detector_type, b.detector_type), ("EPOM", a.epom, b.epom),
                         ("electron applicator", _applicator(a), _applicator(b)),
                         ("profile scan speed", a.raw.get("SCAN_SPEED_PROFILE"), b.raw.get("SCAN_SPEED_PROFILE")),
                         ("PDD scan speed", a.raw.get("SCAN_SPEED_PDD"), b.raw.get("SCAN_SPEED_PDD"))):
        if va is not None and vb is not None and str(va).strip() != str(vb).strip():
            info.append(f"{name} differs: {va} vs {vb}")
    if a.measured is not None and b.measured is not None and b.measured < a.measured:
        info.append(f"the measurement ({b.measured:%Y-%m-%d}) is older than the reference ({a.measured:%Y-%m-%d})")
    return blocking, info


@dataclass
class Pairing:
    measured: Scan
    reference: Scan | None
    notes: list[str] = field(default_factory=list)


def _distance(a: ScanMeta, b: ScanMeta) -> float:
    """How far apart two set-ups are, in mm of field size, depth and SSD: which baseline to name as the nearest one."""
    values = ((a.field_inplane_mm, b.field_inplane_mm), (a.field_crossplane_mm, b.field_crossplane_mm),
              (a.depth_mm, b.depth_mm), (a.ssd_mm, b.ssd_mm))
    return sum(abs(x - y) for x, y in values if x is not None and y is not None)


def pair_scans(references: list[Scan], measurements: list[Scan]) -> list[Pairing]:
    """Find the reference for every measurement under the pairing rule."""
    out: list[Pairing] = []
    for meas in measurements:
        scored = []
        for ref in references:
            blocking, info = setup_differences(ref, meas)
            scored.append((len(blocking), len(info), ref, blocking))
        ok = [s for s in scored if s[0] == 0]
        if not ok:
            if scored:
                nearest = min(scored, key=lambda s, m=meas.meta: (s[0], _distance(s[2].meta, m), s[1]))
                out.append(Pairing(meas, None, [f"no matching reference; nearest ({nearest[2].label}) differs in: "
                                                + "; ".join(nearest[3])]))
            else:
                out.append(Pairing(meas, None, ["no reference scans"]))
            continue
        ok.sort(key=lambda s: (s[1], -(s[2].meta.measured.timestamp() if s[2].meta.measured else 0.0)))
        notes = [] if len(ok) == 1 else [f"{len(ok)} references match; chose {ok[0][2].label}"]
        out.append(Pairing(meas, ok[0][2], notes))
    return out


# -- comparison ---------------------------------------------------------------------------------------------------
def _field_remark(tol: Tolerance, scan: Scan) -> str:
    if not tol.fields_mm:
        return ""
    f = scan.nominal_field_mm
    if f is not None and any(abs(f - g) <= 1.0 for g in tol.fields_mm):
        return ""
    listed = ", ".join(f"{g / 10:g}x{g / 10:g}" for g in tol.fields_mm)
    return f"AERB defines this tolerance for {listed} cm; applied here as well"


def _rows(ra, ma, kind: str, opts: ComparisonOptions, scan: Scan) -> list[Row]:
    tolerances = opts.tolerances.for_kind(kind)
    keys = list(ra.values.keys()) + [k for k in ma.values.keys() if k not in ra.values]
    undefined = ra.not_applicable & ma.not_applicable
    rows = []
    for key in keys:
        rv, mv = ra.values.get(key), ma.values.get(key)
        meta = rv or mv
        r, m = (rv.value if rv else None), (mv.value if mv else None)
        diff = rel = dev = None
        dev_unit = ""
        tol = tolerances.get(key)
        if r is not None and m is not None:
            diff = m - r
            rel = 100.0 * diff / r if r != 0 else None
        if tol is None:
            status = "info" if (r is not None and m is not None) else "n/a"
        elif r is None or m is None:
            status = "n/a" if key in undefined else "missing"
        else:
            dev, dev_unit = tol.deviation(r, m, opts.percent_mode)
            status = "pass" if tol.passes(r, m, opts.percent_mode) else "fail"
        rows.append(Row(key=key, label=meta.label, unit=meta.unit, group=meta.group, reference=r, measured=m,
                        difference=diff, relative_pct=rel, deviation=dev, deviation_unit=dev_unit, tolerance=tol,
                        status=status, remark=_field_remark(tol, scan) if tol else meta.note))
    return rows


def check_limits(analysis: ProfileAnalysis | DepthDoseAnalysis, which: str = "measured") -> list[LimitCheck]:
    """AERB acceptance limits that apply to one analysed scan; ``passed`` is None where the value could not be measured."""
    scan = analysis.scan
    kind = analysis_kind(scan.curve.is_profile, analysis.beam, scan.meta.fff)
    field_mm = scan.nominal_field_mm
    out = []
    for lim in acceptance_limits(scan, kind, field_mm):
        val, number = analysis.values.get(lim.key), analysis.get(lim.key)
        if number is None and lim.key in analysis.not_applicable:
            continue
        out.append(LimitCheck(scan=which, key=lim.key, label=val.label if val else TOLERANCE_LABELS.get(lim.key, lim.key),
                              value=number, limit=lim, passed=None if number is None else lim.check(number)))
    return out


def _profile_options_like(ref: ProfileAnalysis, base: ProfileOptions) -> ProfileOptions:
    """Analyse the measurement along the same path as its reference."""
    if ref.beam == "fff-small":
        return replace(base, beam="fff", small_fff="flattened")
    if ref.beam == "fff" and ref.small_field_rule == "unflat":
        return replace(base, beam="fff", small_fff="unflat")
    return replace(base, beam=ref.beam)


def compare(reference: Scan, measured: Scan, options: ComparisonOptions | None = None,
            force: bool = False) -> Comparison:
    """Compare a measurement with its reference (the baseline)."""
    opts = options or ComparisonOptions()
    if opts.percent_mode not in ("relative", "points"):
        raise ValueError("percent_mode must be 'relative' or 'points'")
    blocking, info = setup_differences(reference, measured)
    if blocking and not force:
        raise NotComparable("the scans do not match: " + "; ".join(blocking))
    if reference.curve.is_profile != measured.curve.is_profile:
        raise NotComparable("a profile cannot be compared with a depth-dose curve")
    warnings: list[str] = []
    shifts = None
    if runs_opposite(reference, measured):
        a, b = (s.axis_direction or f"{s.meta.inplane_axis}/{s.meta.crossplane_axis}" for s in (reference, measured))
        measured = measured.mirrored()
        info.append(f"the position axes run in opposite directions (reference {a}, measurement {b}): the measurement was "
                    "mirrored to the direction of the reference")
    if reference.curve.is_profile:
        ra = analyze_profile(reference, opts.profile)
        ma = analyze_profile(measured, _profile_options_like(ra, opts.profile))
        swapped = _looks_mirrored(ra, ma)
        warnings += [swapped] if swapped else []
        xr, pr, xm, pm = ra.x, ra.p, ma.x, ma.p
        region_fn = ra.region_of
        if opts.centre_profiles:
            sr = ra.centre or 0.0
            sm = ma.centre or 0.0
            shifts = (sr, sm)
            xr, xm = xr - sr, xm - sm
            region_fn = (lambda xs, f=ra.region_of, s=sr: f(np.asarray(xs) + s))
            warnings.append(f"profiles centred for gamma: reference shifted by {-sr:+.2f} mm, measurement by "
                            f"{-sm:+.2f} mm")
    else:
        ra = analyze_depth_dose(reference, opts.depth_dose)
        ma = analyze_depth_dose(measured, replace(opts.depth_dose, beam=ra.beam))
        xr, pr, xm, pm = ra.z, ra.p, ma.z, ma.p
        region_fn = ra.region_of
    kind = analysis_kind(reference.curve.is_profile, ra.beam, reference.meta.fff)
    rows = _rows(ra, ma, kind, opts, reference)
    limits = check_limits(ra, "reference") + check_limits(ma, "measured")
    main = gamma_1d(xr, pr, xm, pm, opts.criteria, norm_value=100.0, regions=region_fn)
    extra = [gamma_1d(xr, pr, xm, pm, c, norm_value=100.0, regions=region_fn) for c in opts.extra_criteria]
    if main.n_outside:
        warnings.append(f"{main.n_outside} reference points lie outside the measured range and were not evaluated")
    return Comparison(reference=reference, measured=measured, reference_analysis=ra, measured_analysis=ma, kind=kind,
                      rows=rows, limits=limits, gamma=main, extra_gamma=extra, options=opts,
                      overridden=blocking, setup_notes=info, shifts=shifts, warnings=warnings)
