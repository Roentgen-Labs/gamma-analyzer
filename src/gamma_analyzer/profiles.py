"""Beam-profile analysis (spec section 4).

* FFF photon fields >= 10x10: AERB un-flat beam method (2012 guideline; AERB QA format section 6) -- inflection
  points, IP separation, RDV, penumbra between 1.6 x RDV and 0.4 x RDV, X90/X75/X60, OAR at +/-3 cm, IEC symmetry --
  with NCS Report 33 values as supplementary information.
* FFF photon fields < 10x10: evaluated as flattened beams, as AERB requires; if the flatness exceeds +/-3 % the
  un-flat criteria are used instead.
* Flattened photons: AERB / IEC 60976 flatness and symmetry in the flattened area, 50 % field size, 80-20 % penumbra,
  with vendor variants for comparison with vendor reports.
* Electrons: AERB 90-50 % separation, symmetry more than 1 cm inside the 90 % line, 80-20 % penumbra.
* Wedged fields: field size and centre only (gamma is the comparison).

Every profile is normalised to its own central-axis value (quadratic fit, spec 4.1); nothing is centred, smoothed or
symmetrised.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .edges import Edge, crossing, inflection_point
from .model import OFFAXIS_MM, Curve, Scan, forced_beam
from .preprocess import (
    REFERENCE_SPREAD_WARN_PCT,
    CaxValue,
    cax_value,
    glitches,
    interp,
    noise_pct,
    prepare,
    reference_spread_pct,
)
from .results import Values

CENTRE_WARN_MM = 1.0  # AERB jaw symmetry tolerance (QA format 2.2.10)
PENUMBRA_STEP_WARN_MM = 1.0
TAIL_LEVEL_PCT = 20.0
AERB_SMALL_FIELD_MM = 100.0
AERB_SMALL_FIELD_FLATNESS_PCT = 3.0
NCS_TOP_MIN_FIELD_MM = 150.0
# Shape test for unlabelled photon beams: dose at 70 % of the half-width (mean of both sides, % of the CAX) that
# separates FFF (below) from flattened beams (above) as a function of the 50 % width, in mm. Midway between the two
# groups in 187 public profiles of known beam type (docs/METHODS.md 2.1); no decision within the margin.
SHAPE_POSITION = 0.7
SHAPE_LIMITS = ((95.0, 94.9), (110.0, 94.6), (150.0, 92.6), (200.0, 89.6), (280.0, 86.3), (400.0, 82.7))
SHAPE_MARGIN_PCT = 0.7
# Measured against stated field width (docs/METHODS.md 5): photon profiles on the principal axes agree within these
# limits; for other scans, and when SSD or depth is missing, only gross errors can be told.
FIELD_WIDTH_TOL_MM, FIELD_WIDTH_TOL_PCT = 3.0, 4.0
FIELD_WIDTH_GROSS = {"electron": (0.7, 1.5), "diagonal": (0.5, 1.1), "wedged": (0.7, 1.3), "no geometry": (0.7, 1.6)}
LOCAL_FIT_SPAN_MM = 25.0  # a profile is not quadratic over a longer stretch: no noise and step test beyond it
NOISE_SPAN_FRACTION = 0.15  # ... and over this part of the field width: in a 2x2 field 7 mm are already curved
SHOULDER_MM, SHOULDER_FRACTION = 15.0, 0.1  # nor in this distance from the field edge (step test)
PROFILE_NOISE_WARN_PCT = 0.15  # METHODS.md: noise biases max-based flatness/symmetry by ~3.5 x noise
NOISE_MAX_BIAS_FACTOR = 3.5  # Monte Carlo, 1 mm steps over a 20x20 field: 3.1 (flatness) to 3.8 (symmetry)

BEAMS = ("fff", "flattened", "electron", "wedged")
_trapz = getattr(np, "trapezoid", None) or np.trapz


@dataclass
class ProfileOptions:
    beam: str = "auto"  # auto | fff | flattened | electron | wedged
    edge_method: str = "hill"  # FFF inflection point: hill (NCS-33 fit) | cubic (local cubic) | derivative
    region: str = "measured"  # basis of the IEC flattened area: measured width | nominal field (decision D2)
    cax_half_window_mm: float = 5.0
    hill_half_window_mm: float = 8.0
    hill_min_points: int = 8
    oar_offset_mm: float = 30.0
    penumbra_levels: tuple[float, float] = (80.0, 20.0)  # flattened photons and electrons
    small_fff: str = "auto"  # FFF field < 10x10: auto (AERB +/-3 % rule) | flattened | unflat


@dataclass
class ProfileAnalysis:
    scan: Scan
    beam: str  # fff | flattened | electron | wedged
    method: str  # one-line description of the protocol applied
    x: np.ndarray  # positions, mm
    p: np.ndarray  # percent of the CAX value
    cax: CaxValue
    values: Values
    edges: tuple[Edge | None, Edge | None] = (None, None)
    centre: float | None = None  # field centre used for regions (IP midpoint for FFF, 50 % otherwise)
    width: float | None = None  # field width used for regions (IP separation for FFF, 50 % width otherwise)
    outer: tuple[float | None, float | None] = (None, None)  # outer end of each penumbra (0.4 x RDV or 20 %)
    small_field_rule: str | None = None  # FFF < 10x10: "flattened" or "unflat" (AERB 2(c))
    not_applicable: set[str] = field(default_factory=set)  # parameters without a value because the protocol does not
    # define them for this set-up; every other parameter without a value could not be measured
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def get(self, key: str) -> float | None:
        return self.values.number(key)

    def extent(self) -> tuple[float, float] | None:
        """(centre, width) of the field as measured, or from the set-up when the scan does not cover both edges."""
        if self.centre is not None and self.width is not None:
            return self.centre, self.width
        width, m = self.scan.projected_field_mm, self.scan.meta
        if width is None:
            return None
        offset = {Curve.INPLANE: m.collimator_offset_inplane_mm,
                  Curve.CROSSPLANE: m.collimator_offset_crossplane_mm}.get(self.scan.curve, 0.0)
        return offset * (self.scan.magnification or 1.0), width

    def region_of(self, positions: np.ndarray) -> np.ndarray:
        """'in-field' (central 80 % of the field), 'penumbra' or 'out-of-field' for each position."""
        positions = np.asarray(positions, dtype=float)
        out = np.full(positions.shape, "out-of-field", dtype=object)
        extent = self.extent()
        if extent is None:
            return out
        centre, width = extent
        lo, hi = self.outer
        lo = centre - width / 2 if lo is None else lo
        hi = centre + width / 2 if hi is None else hi
        out[(positions >= lo) & (positions <= hi)] = "penumbra"
        out[np.abs(positions - centre) <= 0.4 * width] = "in-field"
        return out


# -- IEC 60976 flattened area -----------------------------------------------------------------------------------
def iec_dm(field_mm: float | None) -> float | None:
    """Distance dm from the field edge to the flattened area along a major axis (IEC 60976 table, mm)."""
    if field_mm is None or field_mm < 50.0:
        return None
    if field_mm <= 100.0:
        return 10.0
    if field_mm <= 300.0:
        return 0.1 * field_mm
    return 30.0


def iec_half_area(width_mm: float | None, nominal_mm: float | None = None, side_ratio: float = 1.0) -> float | None:
    """Half-width of the flattened area for a field of ``width_mm``.

    The IEC row is chosen from the nominal field when it is known, so that a 5x5 field measuring 49.8 mm is not
    excluded; dm then follows from ``width_mm``. On a diagonal the area ends dd = 2 dm before the corner, where dm
    belongs to the side of the field: ``side_ratio`` is side / diagonal (0.707 for a square field).
    """
    if width_mm is None:
        return None
    side = width_mm * side_ratio
    if nominal_mm is not None and nominal_mm * side_ratio >= 50.0 - 1e-6:
        side = max(side, 50.0)
    dm = iec_dm(side)
    if dm is None:
        return None
    a = width_mm / 2.0 - (dm if side_ratio == 1.0 else 2.0 * dm)
    return a if a > 0 else None


def _side_ratio(scan: Scan) -> float:
    if scan.curve is not Curve.DIAGONAL:
        return 1.0
    angle = np.radians(45.0 if scan.meta.scan_angle_deg is None else scan.meta.scan_angle_deg)
    return float(min(abs(np.cos(angle)), abs(np.sin(angle))))


def _half_area(scan: Scan, width: float | None) -> float | None:
    return iec_half_area(width, scan.projected_field_mm or scan.nominal_field_mm, _side_ratio(scan))


def _flattened_half(a: ProfileAnalysis, size: float | None, centre: float | None, width: float | None) -> float | None:
    """Half-width of the IEC flattened area of a field of this size; None when it is not defined, or not known.

    The area lies around the beam axis. In an asymmetric or displaced field one end of it comes close to the field edge,
    and flatness and symmetry would describe the penumbra: at least half of the distance dm must remain on both sides.
    """
    half = _half_area(a.scan, size)
    if half is None:
        if size is not None:
            a.notes.append("IEC 60976 defines the flattened area for fields of 5x5 cm and larger only: flatness and symmetry "
                           "not evaluated")
            a.not_applicable |= {"flatness", "symmetry"}
        return None
    if centre is None or width is None or abs(centre) <= 0.5 * (width / 2 - half):
        return half
    a.not_applicable |= {"flatness", "symmetry"}
    a.warnings.append(f"the field lies {centre:+.1f} mm off the beam axis, so that the flattened area around the axis "
                      "reaches the penumbra: flatness and symmetry not evaluated")
    return None


# -- elementary measures ----------------------------------------------------------------------------------------
def _mirror_grid(x: np.ndarray, a: float) -> np.ndarray:
    limit = min(a, -x[0], x[-1])
    t = np.abs(x[np.abs(x) <= limit])
    return np.unique(np.concatenate((t, [0.0, limit])))


def symmetry_ratio(x: np.ndarray, p: np.ndarray, a: float) -> tuple[float, float]:
    """IEC symmetry: 100 x max over 0 <= t <= a of max(P(t)/P(-t), P(-t)/P(t)); returns (value, position t)."""
    t = _mirror_grid(x, a)
    left, right = np.interp(-t, x, p), np.interp(t, x, p)
    ratio = np.maximum(left / right, right / left)
    i = int(np.argmax(ratio))
    return float(100.0 * ratio[i]), float(t[i])


def flatness_ratio(x: np.ndarray, p: np.ndarray, a: float) -> float:
    """IEC flatness: 100 x Pmax / Pmin within |x| <= a (samples plus the interpolated end points)."""
    vals = np.concatenate((p[np.abs(x) <= a], np.interp([-a, a], x, p)))
    return float(100.0 * vals.max() / vals.min())


def variation_pct(x: np.ndarray, p: np.ndarray, a: float) -> float:
    """100 x (Pmax - Pmin) / (Pmax + Pmin) within |x| <= a: the '+/- %' flatness of vendors and of AERB 2(c)."""
    vals = np.concatenate((p[np.abs(x) <= a], np.interp([-a, a], x, p)))
    return float(100.0 * (vals.max() - vals.min()) / (vals.max() + vals.min()))


def point_difference_symmetry(x: np.ndarray, p: np.ndarray, a: float) -> float:
    """100 x (P(t) - P(-t)) / P(0) at the t in [0, a] where it is largest in magnitude (signed: right - left)."""
    t = _mirror_grid(x, a)
    diff = np.interp(t, x, p) - np.interp(-t, x, p)
    i = int(np.argmax(np.abs(diff)))
    return float(100.0 * diff[i] / np.interp(0.0, x, p))


def area_symmetry(x: np.ndarray, p: np.ndarray, a: float) -> float:
    """NCS-33: 2 (S_left - S_right) / (S_left + S_right) x 100 % within |x| <= a (trapezoidal integration)."""
    t = _mirror_grid(x, a)
    left, right = _trapz(np.interp(-t, x, p), t), _trapz(np.interp(t, x, p), t)
    return float(200.0 * (left - right) / (left + right))


def top_position(x: np.ndarray, p: np.ndarray, half_window: float = 25.0) -> float | None:
    """NCS-33 top of an FFF profile: vertex of a 2nd-order polynomial over the central 5 cm."""
    sel = np.abs(x) <= half_window + 1e-9
    if sel.sum() < 5:
        return None
    c0, c1, c2 = np.polynomial.polynomial.polyfit(x[sel], p[sel], 2)
    if c2 >= 0:
        return None
    return float(-c1 / (2.0 * c2))


def _step_in(x: np.ndarray, a: float | None, b: float | None) -> float | None:
    """Largest sample spacing over the interval [a, b] (including the samples just outside it)."""
    if a is None or b is None:
        return None
    lo, hi = min(a, b), max(a, b)
    i0 = max(int(np.searchsorted(x, lo)) - 1, 0)
    i1 = min(int(np.searchsorted(x, hi)) + 1, x.size)
    seg = x[i0:i1]
    return float(np.max(np.diff(seg))) if seg.size >= 2 else None


# -- beam class -------------------------------------------------------------------------------------------------
def looks_unflattened(x: np.ndarray, p: np.ndarray, width: float | None = None) -> bool | None:
    """Does the profile have the shape of an FFF beam? None when the field is too small or the shape is in between.

    ``width`` is the field width expected from the set-up. It is used when the scan does not reach 50 % on both sides
    (half scans, large fields in a small tank).
    """
    xl, xr = crossing(x, p, 50.0, -1), crossing(x, p, 50.0, +1)
    c = 0.0
    if xl is not None and xr is not None:
        c, width = (xl + xr) / 2, xr - xl
    if width is None or width < SHAPE_LIMITS[0][0]:
        return None
    off = SHAPE_POSITION * width / 2
    at = [q for q in (c - off, c + off) if x[0] <= q <= x[-1]]
    if not at:
        return None
    shoulder = float(np.interp(at, x, p).mean())
    limit = float(np.interp(width, *zip(*SHAPE_LIMITS, strict=True)))
    return None if abs(shoulder - limit) < SHAPE_MARGIN_PCT else shoulder < limit


def _in_field(scan: Scan) -> bool:
    """False for scan lines along or outside the edge of the field, such as the outer rows of a detector array."""
    m = scan.meta
    return not any(size is not None and abs(offset) > 0.4 * size for offset, size in (
        (m.offaxis_inplane_mm, m.field_inplane_mm), (m.offaxis_crossplane_mm, m.field_crossplane_mm)))


def _shape(scan: Scan, x: np.ndarray, p: np.ndarray) -> bool | None:
    m = scan.meta
    if not _in_field(scan):
        return None
    symmetric = max(abs(m.collimator_offset_inplane_mm), abs(m.collimator_offset_crossplane_mm)) < OFFAXIS_MM
    return looks_unflattened(x, p, scan.projected_field_mm if symmetric else None)


def _beam_class(scan: Scan, opts: ProfileOptions, x: np.ndarray, p: np.ndarray) -> tuple[str, list[str]]:
    stated = scan.stated_beam
    if opts.beam != "auto":
        if opts.beam not in BEAMS:
            raise ValueError(f"beam must be one of {BEAMS} or 'auto'")
        agree = stated in (None, opts.beam) or (stated == "photon" and opts.beam != "electron")
        return opts.beam, [] if agree else [forced_beam(stated, opts.beam)]
    if stated not in (None, "photon"):
        return stated, []
    guess = _shape(scan, x, p)
    if guess is None:
        return "flattened", ["beam type (FFF or flattened) not stated in the file and not decidable from the "
                             "profile: analysed as a flattened beam -- set the beam type"]
    kind = "fff" if guess else "flattened"
    return kind, [f"beam type not stated in the file: the profile shape looks {'un-flattened (FFF)' if guess else 'flattened'}"
                  f", analysed as {kind} -- confirm the beam type"]


def _check_shape(scan: Scan, beam: str, x: np.ndarray, p: np.ndarray) -> list[str]:
    """Files and people can label a beam wrongly, and the label decides the protocol."""
    shape = _shape(scan, x, p) if beam in ("fff", "flattened") else None
    if shape is None or shape == (beam == "fff"):
        return []
    said, looks = ("FFF", "a flattened") if beam == "fff" else ("a flattened beam", "an FFF")
    return [f"analysed as {said}, but the profile has the shape of {looks} beam: check the beam type"]


def _check_field_width(a: ProfileAnalysis) -> list[str]:
    """Is this the field the set-up describes? Catches a wrong position unit, field size, SSD or depth."""
    s, m = a.scan, a.scan.meta
    nominal = s.nominal_field_mm
    if a.width is None or nominal is None or not _in_field(s):
        return []
    expected = s.projected_field_mm
    if s.curve is Curve.DIAGONAL or a.beam in ("electron", "wedged") or expected is None:
        kind = ("diagonal" if s.curve is Curve.DIAGONAL else "electron" if a.beam == "electron"
                else "no geometry" if expected is None else "wedged")
        lo, hi = FIELD_WIDTH_GROSS[kind]
        expected = expected or nominal
        ok = lo * expected <= a.width <= hi * expected
    else:
        ok = abs(a.width - expected) <= max(FIELD_WIDTH_TOL_MM, FIELD_WIDTH_TOL_PCT / 100.0 * expected)
    if ok:
        return []
    sad = "" if m.sad_mm in (None, 1000.0) else f", isocentre distance ({m.sad_mm:g} mm)"
    text = (f"the field measures {a.width:.1f} mm, but the set-up gives {expected:.1f} mm at this depth: check the field "
            f"size, SSD{sad} and depth")
    ratio = a.width / expected
    if ratio < 0.2 or ratio > 5.0:
        text += ", and the unit of the positions (cm or mm)"
    other = m.field_crossplane_mm if s.curve is Curve.INPLANE else m.field_inplane_mm if s.curve is Curve.CROSSPLANE else None
    if other is not None and other != nominal and abs(a.width / expected - other / nominal) <= 0.05 * other / nominal:
        text += "; the width fits the other side of the field, so the two sizes may be exchanged"
    return [text]


# -- analyses ---------------------------------------------------------------------------------------------------
def _fff(a: ProfileAnalysis, opts: ProfileOptions) -> None:
    x, p, v = a.x, a.p, a.values
    g = "AERB FFF"
    left = inflection_point(x, p, -1, opts.edge_method, opts.hill_half_window_mm, opts.hill_min_points)
    right = inflection_point(x, p, +1, opts.edge_method, opts.hill_half_window_mm, opts.hill_min_points)
    a.edges = (left, right)
    a.warnings += left.warnings + right.warnings
    how = {"cubic": "local cubic fit", "hill": "Hill (4PL) fit, NCS-33", "derivative": "maximum gradient"}[opts.edge_method]
    v.add("ip_left", "Inflection point left (IPL)", left.position, "mm", g, how)
    v.add("ip_right", "Inflection point right (IPR)", right.position, "mm", g, how)
    sep = centre = None
    if left.position is not None and right.position is not None:
        sep = right.position - left.position
        centre = (left.position + right.position) / 2
    v.add("ip_separation", "Separation of IPL and IPR (field size)", sep, "mm", g, "AERB 6.8")
    v.add("ip_centre", "Field centre (midpoint of IPs)", centre, "mm", g)
    v.add("rdv_left", "RDV left (dose at IPL)", left.rdv, "%", g)
    v.add("rdv_right", "RDV right (dose at IPR)", right.rdv, "%", g)
    outer: list[float | None] = []
    for side, edge, name in ((-1, left, "left"), (+1, right, "right")):
        pen = pa = pb = None
        if edge.rdv is not None:
            if 1.6 * edge.rdv >= 100.0:
                a.notes.append(f"{name}: 1.6 x RDV = {1.6 * edge.rdv:.1f} % is above the CAX dose, so Pa and the "
                               "AERB penumbra are not defined")
                a.not_applicable.add(f"penumbra_{name}")
            pa = crossing(x, p, 1.6 * edge.rdv, side)
            pb = crossing(x, p, 0.4 * edge.rdv, side)
            if pa is not None and pb is not None:
                pen = abs(pb - pa)
            step = _step_in(x, pa if pa is not None else edge.position, pb)
            if step is not None and step > PENUMBRA_STEP_WARN_MM + 1e-9:
                a.warnings.append(f"{name} penumbra sampled at {step:.2g} mm steps (> {PENUMBRA_STEP_WARN_MM:g} mm)")
        outer.append(pb)
        v.add(f"penumbra_{name}", f"Penumbra {name} (Pb-Pa, 1.6/0.4 x RDV)", pen, "mm", g, "AERB 6.12")
    a.outer = (outer[0], outer[1])
    for level in (90, 75, 60):
        xl, xr = crossing(x, p, level, -1), crossing(x, p, level, +1)
        width = (xr - xl) if xl is not None and xr is not None else None
        v.add(f"x{level}_width", f"X{level} lateral width", width, "mm", g,
              {90: "AERB 6.9", 75: "AERB 6.10", 60: "AERB 6.11"}[level])
        v.add(f"x{level}_left", f"X{level} distance left of CAX", None if xl is None else -xl, "mm", g)
        v.add(f"x{level}_right", f"X{level} distance right of CAX", xr, "mm", g)
    off = opts.oar_offset_mm
    om, op = interp(x, p, -off), interp(x, p, off)
    v.add("oar_minus", f"OAR at -{off:g} mm", om, "%", g, "AERB 6.3/6.4 (10x10, 10 cm depth)")
    v.add("oar_plus", f"OAR at +{off:g} mm", op, "%", g, "AERB 6.3/6.4 (10x10, 10 cm depth)")
    v.add("oar_mean", f"OAR mean of +/-{off:g} mm", None if om is None or op is None else (om + op) / 2, "%", g)
    half = _flattened_half(a, sep if opts.region == "measured" else a.scan.projected_field_mm, centre, sep)
    sym = None
    if half is not None:
        sym, _ = symmetry_ratio(x, p, half)
        v.add("evaluated_halfwidth", "Half-width of the IEC area evaluated", half, "mm", "IEC 60976",
              f"from the {'IP separation' if opts.region == 'measured' else 'nominal field'}")
    v.add("symmetry", "Symmetry (IEC: max ratio of symmetric points)", sym, "%", "AERB/IEC 60976", "AERB 6.7")
    n = "NCS-33"
    v.add("area_symmetry", "Area symmetry (left - right)", None if half is None else area_symmetry(x, p, half),
          "%", n)
    top = top_position(x, p) if sep is not None and sep >= NCS_TOP_MIN_FIELD_MM else None
    v.add("top_position", "Top position (vertex, central 5 cm)", top, "mm", n,
          "" if top is not None else "fields of 15x15 and larger only")
    v.add("slope_left", "Penumbra gradient at IPL", left.slope, "%/mm", n)
    v.add("slope_right", "Penumbra gradient at IPR", right.slope, "%/mm", n)
    fproj = a.scan.projected_field_mm
    if fproj is not None:
        for frac in (0.8, 0.5, 0.2):
            v.add(f"pep_m{int(frac * 100)}", f"Profile at -{frac:.0%} of half field", interp(x, p, -frac * fproj / 2),
                  "%", n, f"x = -{frac * fproj / 2:.1f} mm")
        for frac in (0.2, 0.5, 0.8):
            v.add(f"pep_p{int(frac * 100)}", f"Profile at +{frac:.0%} of half field", interp(x, p, frac * fproj / 2),
                  "%", n, f"x = +{frac * fproj / 2:.1f} mm")
    _fifty(a, informative=True)
    a.centre, a.width = centre, sep
    if centre is not None and abs(centre) > CENTRE_WARN_MM:
        a.warnings.append(f"field centre (IP midpoint) is {centre:+.2f} mm from the CAX (> {CENTRE_WARN_MM:g} mm)")


def _fifty(a: ProfileAnalysis, informative: bool = False) -> tuple[float | None, float | None, float | None, float | None]:
    x, p, v = a.x, a.p, a.values
    xl, xr = crossing(x, p, 50.0, -1), crossing(x, p, 50.0, +1)
    width = centre = None
    if xl is not None and xr is not None:
        width, centre = xr - xl, (xl + xr) / 2
    g = "Info" if informative else "IEC 60976"
    v.add("width50", "Field width at 50 %", width, "mm", g)
    v.add("centre50", "Field centre at 50 %", centre, "mm", g)
    return xl, xr, width, centre


def _penumbra_pair(a: ProfileAnalysis, hi: float, lo: float, group: str, note: str) -> tuple[float | None, float | None]:
    x, p = a.x, a.p
    outer = []
    for side, name in ((-1, "left"), (+1, "right")):
        xh, xlo = crossing(x, p, hi, side), crossing(x, p, lo, side)
        pen = abs(xlo - xh) if xh is not None and xlo is not None else None
        a.values.add(f"penumbra_{name}", f"Penumbra {name} ({hi:g}-{lo:g} %)", pen, "mm", group, note)
        step = _step_in(x, xh, xlo)
        if step is not None and step > PENUMBRA_STEP_WARN_MM + 1e-9:
            a.warnings.append(f"{name} penumbra sampled at {step:.2g} mm steps (> {PENUMBRA_STEP_WARN_MM:g} mm)")
        outer.append(xlo)
    return outer[0], outer[1]


def _flattened(a: ProfileAnalysis, opts: ProfileOptions) -> None:
    x, p, v = a.x, a.p, a.values
    _, _, width, centre = _fifty(a)
    hi, lo = opts.penumbra_levels
    a.outer = _penumbra_pair(a, hi, lo, "IEC 60976", "AERB 2.6.8: <= 10 mm for 10x10 at dmax")
    size = width if opts.region == "measured" else a.scan.projected_field_mm
    half = _flattened_half(a, size, centre, width)
    flat = sym = None
    if size is None:
        a.notes.append(("the scan does not reach the 50 % level on both sides, so the field width is not known" if
                        opts.region == "measured" else "the nominal field size is not known") +
                       ": flatness and symmetry not evaluated")
    elif half is not None:
        flat = flatness_ratio(x, p, half)
        sym, _ = symmetry_ratio(x, p, half)
        v.add("evaluated_halfwidth", "Half-width of the IEC flattened area", half, "mm", "IEC 60976",
              f"from the {'50 % width' if opts.region == 'measured' else 'nominal field'}")
    v.add("flatness", "Flatness (IEC: Dmax/Dmin in flattened area)", flat, "%", "AERB/IEC 60976",
          "AERB 2.6.6: <= 106 % (5x5 to 30x30), < 110 % (> 30x30)")
    v.add("symmetry", "Symmetry (IEC: max ratio of symmetric points)", sym, "%", "AERB/IEC 60976",
          "AERB 2.6.7: <= 103 %")
    if half is not None:
        v.add("flatness_pm", "Flatness +/- (variation in flattened area)", variation_pct(x, p, half), "%",
              "AERB/IEC 60976", "100 (max - min)/(max + min)")
        inner = p[np.abs(x) <= half]
        v.add("horn_ratio", "Maximum in flattened area / CAX", float(inner.max()) if inner.size else None, "%",
              "Info")
    if width is not None and abs(centre or 0.0) <= 0.05 * width:
        a80 = 0.4 * width
        vend = "Vendor (80 % of field)"
        v.add("flatness_variation_80", "Flatness, variation over 80 % of field", variation_pct(x, p, a80), "%", vend)
        v.add("symmetry_point_80", "Symmetry, point difference over 80 % of field (R - L)",
              point_difference_symmetry(x, p, a80), "%", vend)
    if half is not None:
        v.add("area_symmetry", "Area symmetry (left - right)", area_symmetry(x, p, half), "%", "NCS-33")
    a.centre, a.width = centre, width
    if centre is not None and abs(centre) > CENTRE_WARN_MM:
        a.warnings.append(f"field centre (50 %) is {centre:+.2f} mm from the CAX (> {CENTRE_WARN_MM:g} mm)")


def _electron(a: ProfileAnalysis, opts: ProfileOptions) -> None:
    x, p, v = a.x, a.p, a.values
    g = "AERB electrons"
    _, _, width, centre = _fifty(a)
    x90 = {}
    for side, name in ((-1, "left"), (+1, "right")):
        x90[side] = crossing(x, p, 90.0, side)
        x50 = crossing(x, p, 50.0, side)
        sep = abs(x50 - x90[side]) if x50 is not None and x90[side] is not None else None
        v.add(f"sep90_50_{name}", f"90-50 % separation {name}", sep, "mm", g, "AERB 2.7.2: <= 10 mm")
    sym = None
    if x90[-1] is not None and x90[1] is not None:
        half = min(-x90[-1], x90[1]) - 10.0
        if half > 0:
            sym, _ = symmetry_ratio(x, p, half)
            v.add("evaluated_halfwidth", "Half-width evaluated (1 cm inside the 90 % points)", half, "mm", g)
        else:
            a.not_applicable.add("symmetry")
    v.add("symmetry", "Symmetry (max ratio, > 1 cm inside the 90 % line)", sym, "%", g, "AERB 2.7.3: <= 105 %")
    hi, lo = opts.penumbra_levels
    a.outer = _penumbra_pair(a, hi, lo, g, "AERB 2.7.4: <= 15 mm at dmax, 10x10")
    a.centre, a.width = centre, width
    if centre is not None and abs(centre) > CENTRE_WARN_MM:
        a.warnings.append(f"field centre (50 %) is {centre:+.2f} mm from the CAX (> {CENTRE_WARN_MM:g} mm)")


def _wedged(a: ProfileAnalysis, opts: ProfileOptions) -> None:
    xl, xr, width, centre = _fifty(a)
    hi, lo = opts.penumbra_levels
    a.outer = (crossing(a.x, a.p, lo, -1), crossing(a.x, a.p, lo, +1))
    a.centre, a.width = centre, width
    a.notes.append("wedged field: no flatness or symmetry; compare with gamma")


def _quality(a: ProfileAnalysis) -> None:
    x, p, v = a.x, a.p, a.values
    q = "Quality"
    v.add("cax_difference", "CAX value: fit minus interpolation", a.cax.difference_pct, "%", q, a.cax.method)
    centre, width = a.extent() or (0.0, 0.0)
    noise = noise_pct(x, p, p >= 80.0, max_span=min(LOCAL_FIT_SPAN_MM, NOISE_SPAN_FRACTION * width or LOCAL_FIT_SPAN_MM))
    v.add("noise", "Random noise in the field (1 SD)", noise, "%", q)
    sensitive = any(a.get(key) is not None for key in ("flatness", "symmetry", "x90_width"))
    if noise is not None and noise > PROFILE_NOISE_WARN_PCT and sensitive:
        a.warnings.append(f"noise {noise:.2f} % (> {PROFILE_NOISE_WARN_PCT:g} %): flatness and symmetry (maxima over many "
                          f"points) are raised by about {NOISE_MAX_BIAS_FACTOR * noise:.1f} % and low-gradient "
                          "crossings such as X90 are uncertain; compare with a baseline of similar noise")
    inner = np.abs(x - centre) <= width / 2 - max(SHOULDER_MM, SHOULDER_FRACTION * width)
    for pos, dev in glitches(x, p, inner, max_span=LOCAL_FIT_SPAN_MM):
        a.warnings.append(f"step or spike in the profile near {pos:+.1f} mm: {dev:+.2f} % of the CAX value "
                          "(beam or detector glitch?)")
    spread = reference_spread_pct(a.scan.reference_signal)
    v.add("reference_spread", "Reference chamber spread (max-min)/mean", spread, "%", q)
    if spread is not None and spread > REFERENCE_SPREAD_WARN_PCT:
        a.warnings.append(f"reference chamber varied by {spread:.2f} % during the scan (> {REFERENCE_SPREAD_WARN_PCT:g} %)")
    for name, value in (("left", p[0]), ("right", p[-1])):
        if value > TAIL_LEVEL_PCT:
            a.warnings.append(f"scan does not reach the {TAIL_LEVEL_PCT:g} % level on the {name} "
                              f"(ends at {value:.1f} %)")


def analyze_profile(scan: Scan, options: ProfileOptions | None = None) -> ProfileAnalysis:
    """Analyse one profile with the protocol that applies to its beam (see the module docstring)."""
    opts = options or ProfileOptions()
    if not scan.curve.is_profile:
        raise ValueError("analyze_profile needs a profile; use analyze_depth_dose for depth-dose curves")
    prep = prepare(scan.positions, scan.values)
    x, y = prep.x, prep.y
    rough = 100.0 * y / max(float(np.interp(0.0, x, y)), 1e-30)
    xl, xr = crossing(x, rough, 50.0, -1), crossing(x, rough, 50.0, +1)
    hw = opts.cax_half_window_mm
    if xl is not None and xr is not None:
        hw = min(hw, max(0.2 * (xr - xl) / 2, 1.0))
    cax = cax_value(x, y, half_window=hw)
    p = 100.0 * y / cax.value
    beam, notes = _beam_class(scan, opts, x, p)
    analysis = ProfileAnalysis(scan=scan, beam=beam, method="", x=x, p=p, cax=cax, values=Values(),
                               warnings=list(scan.warnings) + prep.warnings + cax.warnings + notes)
    if beam == "fff":
        nominal = scan.nominal_field_mm
        xl, xr = crossing(x, p, 50.0, -1), crossing(x, p, 50.0, +1)
        width50 = (xr - xl) if xl is not None and xr is not None else None
        side = _side_ratio(scan)
        small = nominal * side < AERB_SMALL_FIELD_MM - 1e-6 if nominal is not None else (
            width50 is not None and width50 * side < AERB_SMALL_FIELD_MM)
        if small:
            half = _half_area(scan, width50)
            pm = variation_pct(x, p, half) if half is not None else None
            unflat = (pm is not None and pm > AERB_SMALL_FIELD_FLATNESS_PCT) if opts.small_fff == "auto" else (
                opts.small_fff == "unflat")
            if opts.small_fff not in ("auto", "flattened", "unflat"):
                raise ValueError("small_fff must be 'auto', 'flattened' or 'unflat'")
            if unflat:
                why = (f"flatness +/-{pm:.2f} % (> +/-3 %)" if opts.small_fff == "auto" and pm is not None
                       else "as for its reference")
                analysis.notes.append(f"FFF field below 10x10, {why}: AERB 2(c) un-flat beam criteria applied")
                _fff(analysis, opts)
                analysis.small_field_rule = "unflat"
                analysis.method = "AERB un-flat beam method (field below 10x10, AERB 2(c))"
            else:
                analysis.small_field_rule = "flattened"
                _flattened(analysis, opts)
                analysis.beam = "fff-small"
                analysis.method = "AERB 2(c): FFF field below 10x10 evaluated as a flattened beam (IEC 60976)"
                analysis.notes.append("AERB 2(c): FFF fields smaller than 10x10 are evaluated with the methods for "
                                      "flattened beams" + (f" (flatness +/-{pm:.2f} % <= +/-3 %)" if pm is not None else ""))
        else:
            _fff(analysis, opts)
            analysis.method = "AERB un-flat (FFF) beam method, 2012 guideline / QA format section 6"
    elif beam == "flattened":
        _flattened(analysis, opts)
        analysis.method = "AERB / IEC 60976 flattened photon beam"
    elif beam == "electron":
        _electron(analysis, opts)
        analysis.method = "AERB / IEC electron beam"
    else:
        _wedged(analysis, opts)
        analysis.method = "wedged field: field size only"
    analysis.warnings += _check_shape(scan, beam, x, p) + _check_field_width(analysis)
    _quality(analysis)
    return analysis
