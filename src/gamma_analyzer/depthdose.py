"""Depth-dose analysis (spec section 5): photon and electron parameters from a central-axis depth curve.

Depths are in mm and the curve is normalised to its fitted maximum (100 %).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .edges import crossing, deepest_crossing
from .model import Scan, forced_beam
from .preprocess import (
    NOISE_WARN_PCT,
    REFERENCE_SPREAD_WARN_PCT,
    glitches,
    interp,
    noise_pct,
    prepare,
    reference_spread_pct,
)
from .results import Values

THIMBLE_WORDS = ("THIMBLE", "CYLINDRICAL", "SEMIFLEX", "FARMER", "FC65", "CC13", "CC04", "CC08", "PINPOINT",
                 "31010", "31013", "31016", "31021", "31022", "30013")
PHOTON_DMAX_MM = (3.0, 45.0)  # 60Co 5 mm, 25 MV about 35 mm: outside this range the depths are not in mm
ELECTRON_ENERGY_RATIO = (0.6, 1.4)  # 2.33 R50 (cm) / nominal energy: 0.90-0.99 on public scans of 6-22 MeV
FLAT_PEAK_MM = 10.0  # electrons: a 99 % plateau wider than this makes R100 uncertain by several mm (METHODS.md)


@dataclass
class DepthDoseOptions:
    beam: str = "auto"  # auto | photon | electron
    dmax_level_pct: float = 95.0  # dmax fit: contiguous samples above this percentage of the highest sample
    dmax_degree: int = 4  # polynomial degree of the dmax fit
    dmax_min_points: int = 9
    pdd_depths_mm: tuple[float, ...] = (50.0, 100.0, 200.0)
    ionisation: bool | None = None  # electrons: the curve is a depth-ionisation curve (None: from the file)
    surface_depth_mm: float = 0.5


@dataclass
class DmaxFit:
    depth: float  # mm
    value: float  # fitted maximum, file units
    grid_depth: float  # depth of the highest sample
    grid_value: float
    n_points: int
    window: tuple[float, float]
    method: str
    warnings: list[str] = field(default_factory=list)


def fit_dmax(z: np.ndarray, d: np.ndarray, level_pct: float = 95.0, degree: int = 4,
             min_points: int = 9) -> DmaxFit:
    """Maximum of a least-squares polynomial through the contiguous samples above ``level_pct`` of the highest one.

    A depth-dose peak is asymmetric (steep build-up, gentle fall-off), so a quadratic through the top of the curve
    is biased towards larger depths (0.6-1.4 mm on analytic 4-18 MV curves). A quartic through the samples above
    95 % keeps the bias within 0.2 mm on the same curves (docs/METHODS.md). The window is widened to
    ``min_points`` samples when the peak is sharp; the highest sample is used, with a warning, if the polynomial
    maximum falls on the edge of the window.
    """
    i = int(np.argmax(d))
    thr = level_pct / 100.0 * d[i]
    lo = hi = i
    while lo > 0 and d[lo - 1] >= thr:
        lo -= 1
    while hi < d.size - 1 and d[hi + 1] >= thr:
        hi += 1
    while hi - lo + 1 < min_points and (lo > 0 or hi < d.size - 1):
        if lo > 0:
            lo -= 1
        if hi - lo + 1 < min_points and hi < d.size - 1:
            hi += 1
    zz, dd = z[lo:hi + 1], d[lo:hi + 1]
    warnings: list[str] = []
    deg = min(degree, zz.size - 2)
    if deg >= 2:
        coef = np.polynomial.polynomial.polyfit(zz - z[i], dd, deg)
        grid = np.linspace(zz[0] - z[i], zz[-1] - z[i], 4001)
        vals = np.polynomial.polynomial.polyval(grid, coef)
        k = int(np.argmax(vals))
        if 0 < k < grid.size - 1:
            # refine on the polynomial: root of its derivative next to the grid maximum
            der = np.polynomial.polynomial.polyder(coef)
            roots = np.polynomial.polynomial.polyroots(der)
            roots = roots[np.isreal(roots)].real
            roots = roots[(roots > grid[k - 1]) & (roots < grid[k + 1])]
            zv = float(roots[0]) if roots.size else float(grid[k])
            return DmaxFit(depth=float(z[i] + zv), value=float(np.polynomial.polynomial.polyval(zv, coef)),
                           grid_depth=float(z[i]), grid_value=float(d[i]), n_points=int(zz.size),
                           window=(float(zz[0]), float(zz[-1])),
                           method=f"degree-{deg} polynomial through {zz.size} samples >= {level_pct:g} % of maximum")
        warnings.append("dmax fit unreliable (maximum on the edge of the fit window): highest sample used")
    else:
        warnings.append("too few samples around the maximum: highest sample used for dmax")
    return DmaxFit(depth=float(z[i]), value=float(d[i]), grid_depth=float(z[i]), grid_value=float(d[i]),
                   n_points=int(zz.size), window=(float(zz[0]), float(zz[-1])), method="highest sample",
                   warnings=warnings)


@dataclass
class PracticalRange:
    rp: float  # mm
    tangent_depth: float  # depth of the steepest descent
    tangent_slope: float  # %/mm (negative)
    tail: tuple[float, float] | None  # tail line (intercept %, slope %/mm); None if no tail was measured
    warnings: list[str] = field(default_factory=list)


def _local_slope(z: np.ndarray, p: np.ndarray, i: int, half_window: float) -> tuple[float, float]:
    """(value, slope) at sample ``i`` of a cubic through the samples within ``half_window`` mm (at least 6)."""
    distance = np.abs(z - z[i])
    sel = distance <= half_window + 1e-9
    if sel.sum() < 6:
        sel = distance <= np.sort(distance)[5]
    c = np.polynomial.polynomial.polyfit(z[sel] - z[i], p[sel], 3)
    return float(c[0]), float(c[1])


def practical_range(z: np.ndarray, p: np.ndarray, dmax: float) -> PracticalRange | None:
    """Rp: tangent at the steepest descent intersected with a straight-line fit of the bremsstrahlung tail.

    The slope at each sample comes from a cubic fitted at the real positions over +/- half the distance between R80 and
    R20 (at least +/-2 mm). Differences between neighbouring samples would make single steps of a rounded or unevenly
    sampled curve look steep, and a fixed window would flatten the short fall-off of low energies.
    """
    if (z > dmax).sum() < 7:
        return None
    r80, r50, r20 = (deepest_crossing(z, p, level, after=dmax) for level in (80.0, 50.0, 20.0))
    if r80 is None or r50 is None:
        return None
    half_window = max(2.0, 0.5 * (r20 - r80) if r20 is not None else r50 - r80)
    tangents = [(slope, float(z[i]), value) for i in np.nonzero((z > dmax) & (p > 10.0) & (p < 99.0))[0]
                for value, slope in [_local_slope(z, p, i, half_window)] if 15.0 < value < 95.0]
    if not tangents:
        return None
    slope, z_k, p_k = min(tangents)
    if slope >= 0:
        return None
    z_zero = z_k - p_k / slope
    warnings: list[str] = []
    tail_mask = z >= z_zero + max(5.0, 0.1 * z_zero)
    if tail_mask.sum() >= 5:
        b, a = np.polyfit(z[tail_mask], p[tail_mask], 1)  # p = a + b z
        rp = (a - p_k + slope * z_k) / (slope - b)
        return PracticalRange(rp=float(rp), tangent_depth=z_k, tangent_slope=slope, tail=(float(a), float(b)))
    warnings.append("no bremsstrahlung tail measured: Rp taken where the steepest tangent reaches zero dose")
    return PracticalRange(rp=float(z_zero), tangent_depth=z_k, tangent_slope=slope, tail=None, warnings=warnings)


def r50_from_i50_cm(i50_cm: float) -> float:
    """TRS-398 Rev.1 Eq. (37) (same as trs398-calibrator): R50 from I50, both in g/cm2."""
    return 1.029 * i50_cm - 0.06 if i50_cm <= 10.0 else 1.059 * i50_cm - 0.37


def tpr2010_from_pdd2010(ratio: float) -> float:
    """TRS-398: TPR20,10 = 1.2661 PDD20,10 - 0.0595 (10x10, SSD 100 cm)."""
    return 1.2661 * ratio - 0.0595


def tpr2010_from_pdd10(pdd10: float) -> float:
    """TRS-398: TPR20,10 = -0.7898 + 0.0329 PDD10 - 0.000166 PDD10^2 (PDD10 in %; 10x10, SSD 100 cm)."""
    return -0.7898 + 0.0329 * pdd10 - 0.000166 * pdd10 * pdd10


def is_thimble(scan: Scan) -> bool | None:
    text = " ".join(filter(None, [scan.meta.detector_type, scan.meta.detector])).upper()
    if not text:
        return None
    if any(word in text for word in THIMBLE_WORDS):
        return True
    if "ION_CHAMBER" in text:
        return None  # could be plane-parallel or cylindrical
    return False


@dataclass
class DepthDoseAnalysis:
    scan: Scan
    beam: str  # photon | electron
    method: str
    z: np.ndarray  # depth, mm
    p: np.ndarray  # percent of the fitted maximum
    dmax: DmaxFit
    values: Values
    rp: PracticalRange | None = None
    not_applicable: set[str] = field(default_factory=set)  # parameters without a value because the protocol does not
    # define them for this set-up; every other parameter without a value could not be measured
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def get(self, key: str) -> float | None:
        return self.values.number(key)

    def region_of(self, depths: np.ndarray) -> np.ndarray:
        """'build-up' (shallower than dmax), 'fall-off', and for electrons 'tail' (deeper than Rp)."""
        depths = np.asarray(depths, dtype=float)
        out = np.where(depths < self.dmax.depth, "build-up", "fall-off").astype(object)
        if self.rp is not None:
            out[depths > self.rp.rp] = "tail"
        return out


def looks_like_electrons(z: np.ndarray, p: np.ndarray) -> bool | None:
    z80, z50, z20 = (deepest_crossing(z, p, lvl, after=float(z[int(np.argmax(p))])) for lvl in (80.0, 50.0, 20.0))
    if z80 is None or z50 is None or z20 is None:
        return None if z50 is None else False
    return bool((z20 - z80) / z50 < 1.0)


def _beam(scan: Scan, opts: DepthDoseOptions, z: np.ndarray, p: np.ndarray) -> tuple[str, list[str]]:
    stated = scan.stated_beam
    if opts.beam in ("photon", "electron"):
        agree = stated is None or (stated == "electron") == (opts.beam == "electron")
        return opts.beam, [] if agree else [forced_beam(stated, opts.beam)]
    if opts.beam != "auto":
        raise ValueError("beam must be 'auto', 'photon' or 'electron'")
    if stated is not None:
        return "electron" if stated == "electron" else "photon", []
    guess = looks_like_electrons(z, p)
    kind = "electron" if guess else "photon"
    return kind, [f"modality not stated in the file: the curve looks like a{'n electron' if guess else ' photon'} "
                  f"depth-dose curve -- confirm the modality"]


def analyze_depth_dose(scan: Scan, options: DepthDoseOptions | None = None) -> DepthDoseAnalysis:
    opts = options or DepthDoseOptions()
    if scan.curve.is_profile:
        raise ValueError("analyze_depth_dose needs a depth-dose curve; use analyze_profile for profiles")
    prep = prepare(scan.positions, scan.values)
    z, d = prep.x, prep.y
    if z[0] < -1e-6:
        prep.warnings.append(f"curve starts above the surface ({z[0]:g} mm); negative depths ignored")
        keep = z >= 0
        z, d = z[keep], d[keep]
    fit = fit_dmax(z, d, opts.dmax_level_pct, opts.dmax_degree, opts.dmax_min_points)
    p = 100.0 * d / fit.value
    beam, notes = _beam(scan, opts, z, p)
    a = DepthDoseAnalysis(scan=scan, beam=beam, method="", z=z, p=p, dmax=fit, values=Values(),
                          warnings=list(scan.warnings) + prep.warnings + fit.warnings + notes)
    if beam == "photon":
        _photon(a, opts)
    else:
        _electron(a, opts)
    _common(a, opts)
    return a


def _photon(a: DepthDoseAnalysis, opts: DepthDoseOptions) -> None:
    z, p, v, s = a.z, a.p, a.values, a.scan
    a.method = "photon depth dose (dmax from a polynomial fit of the peak; TRS-398 TPR20,10 estimates)"
    fff = bool(s.meta.fff)
    g = "AERB FFF" if fff else "AERB/TRS-398"
    v.add("dmax", "Depth of maximum dose (dmax)", a.dmax.depth, "mm", g,
          ("AERB 6.5" if fff else "AERB 2.6.12") + "; " + a.dmax.method)
    v.add("dmax_grid", "Depth of the highest sample", a.dmax.grid_depth, "mm", "Info")
    if not PHOTON_DMAX_MM[0] <= a.dmax.depth <= PHOTON_DMAX_MM[1]:
        a.warnings.append(f"dmax at {a.dmax.depth:.1f} mm is not plausible for a photon beam: check the unit of the depths "
                          "(cm or mm) and the modality")
    pdd: dict[float, float | None] = {}
    for depth in opts.pdd_depths_mm:
        pdd[depth] = interp(z, p, depth)
        note = ("AERB 6.6" if fff else "AERB 2.6.13") if abs(depth - 100.0) < 1e-6 else ""
        v.add(f"pdd{depth:g}", f"PDD at {depth / 10:g} cm", pdd[depth], "%", g if note else "", note)
        if pdd[depth] is None and depth <= 200.0:
            a.warnings.append(f"curve ends at {z[-1]:g} mm: no PDD at {depth / 10:g} cm")
    p10, p20 = interp(z, p, 100.0), interp(z, p, 200.0)
    ratio = p20 / p10 if p10 and p20 else None
    v.add("pdd20_10", "PDD20,10 (PDD at 20 cm / PDD at 10 cm)", ratio, "", "TRS-398")
    field_ok = s.is_square and s.meta.field_inplane_mm is not None and abs(s.meta.field_inplane_mm - 100.0) <= 1.0
    ssd_ok = s.meta.ssd_mm is not None and abs(s.meta.ssd_mm - 1000.0) <= 1.0
    known = s.meta.field_inplane_mm is not None and s.meta.ssd_mm is not None
    t1 = t2 = None
    if ratio is not None and p10 is not None and (field_ok and ssd_ok or not known):
        t1, t2 = tpr2010_from_pdd2010(ratio), tpr2010_from_pdd10(p10)
        if not known:
            a.warnings.append("TPR20,10 estimated although the field size or SSD is not in the file: valid for "
                              "10x10 at SSD 100 cm only")
    elif known and not (field_ok and ssd_ok):
        a.not_applicable.add("tpr20_10")
        if ratio is not None:
            a.notes.append("TPR20,10 is estimated only for 10x10 at SSD 100 cm")
    note = "estimate (TRS-398); AERB 6.1 asks for a measured TPR20/10" if fff else "estimate (TRS-398)"
    v.add("tpr20_10", "TPR20,10 from PDD20,10 (estimate)", t1, "", "TRS-398", note)
    v.add("tpr20_10_pdd10", "TPR20,10 from PDD10 (estimate)", t2, "", "TRS-398", note)
    if (t1 is not None) and fff:
        a.notes.append("TRS-398 PDD-to-TPR relations were derived for flattened beams; for FFF beams they are "
                       "an approximation (constancy use only)")


def _electron(a: DepthDoseAnalysis, opts: DepthDoseOptions) -> None:
    z, p, v, s = a.z, a.p, a.values, a.scan
    ion = s.meta.ionisation if opts.ionisation is None else opts.ionisation
    a.method = "electron depth " + ("ionisation (I50 -> R50, TRS-398 Rev.1 Eq. 37)" if ion else "dose")
    g = "AERB electrons"
    after = a.dmax.depth
    v.add("r100", "R100 (dmax)", a.dmax.depth, "mm", g, "AERB 2.7.5; " + a.dmax.method)
    lo, hi = crossing(z, p, 99.0, -1, start=a.dmax.depth), crossing(z, p, 99.0, +1, start=a.dmax.depth)
    lo = float(z[0]) if lo is None else lo
    plateau = None if hi is None else hi - lo
    v.add("plateau99", "Depth range within 1 % of the maximum", plateau, "mm", "Info",
          "" if plateau is None else f"{lo:.1f} to {hi:.1f} mm")
    if plateau is not None and plateau > FLAT_PEAK_MM:
        a.notes.append(f"flat peak: the dose is within 1 % of its maximum from {lo:.1f} to {hi:.1f} mm, so R100 is "
                       "uncertain by several millimetres; R50 and Rp are the robust range parameters")
    tag = "I" if ion else "R"
    levels = {}
    for level in (90, 80, 50):
        levels[level] = deepest_crossing(z, p, float(level), after)
        v.add(f"{tag.lower()}{level}", f"{tag}{level}", levels[level], "mm", g)
    r50 = levels[50]
    if ion and levels[50] is not None:
        r50 = 10.0 * r50_from_i50_cm(levels[50] / 10.0)
        v.add("r50", "R50 from I50 (TRS-398 Rev.1 Eq. 37)", r50, "mm", "TRS-398")
    rp = practical_range(z, p, a.dmax.depth)
    a.rp = rp
    v.add("rp", "Practical range Rp", None if rp is None else rp.rp, "mm", g, "steepest tangent x bremsstrahlung tail line")
    dx = None if rp is None or rp.tail is None else rp.tail[0] + rp.tail[1] * rp.rp
    v.add("dx", "X-ray contamination (tail at Rp)", dx, "%", g, "AERB 2.7.6; bremsstrahlung tail line at Rp")
    if rp is not None:
        a.warnings += rp.warnings
        v.add("dx_rp100", "Dose 10 cm beyond Rp", interp(z, p, rp.rp + 100.0), "%", g,
              "alternative to the tail at Rp" if z[-1] >= rp.rp + 100.0 else "scan too short")
        rp_cm = rp.rp / 10.0
        v.add("ep0", "Ep,0 most probable energy at surface", 0.22 + 1.98 * rp_cm + 0.0025 * rp_cm ** 2, "MeV",
              "Info", "Ep,0 = 0.22 + 1.98 Rp + 0.0025 Rp^2 (Rp in cm)")
    else:
        a.warnings.append("practical range not found (curve too short or no descending part)")
    if r50 is not None:
        r50_cm = r50 / 10.0
        v.add("e0", "Mean energy at surface E0 = 2.33 R50", 2.33 * r50_cm, "MeV", "Info",
              "R50 in cm; relation of TG-21 and the older IAEA protocols, approximate")
        v.add("zref", "Reference depth z_ref = 0.6 R50 - 0.1", 10.0 * (0.6 * r50_cm - 0.1), "mm", "TRS-398")
        lo_ratio, hi_ratio = ELECTRON_ENERGY_RATIO
        if s.meta.energy and not lo_ratio <= 2.33 * r50_cm / s.meta.energy <= hi_ratio:
            a.warnings.append(f"R50 = {r50:.1f} mm belongs to electrons of about {2.33 * r50_cm:.1f} MeV, not "
                              f"{s.meta.energy:g} MeV: check the energy and the unit of the depths (cm or mm)")
    if ion:
        a.notes.append("depth-ionisation curve: R90/R80/Rp are ionisation values; only R50 is converted "
                       "(full stopping-power conversion is planned for version 1.1)")


def _common(a: DepthDoseAnalysis, opts: DepthDoseOptions) -> None:
    z, p, v = a.z, a.p, a.values
    ds = interp(z, p, opts.surface_depth_mm) if z[0] <= opts.surface_depth_mm + 1e-9 else None
    v.add("surface_dose", f"Surface dose D({opts.surface_depth_mm:g} mm)/Dmax", ds, "%",
          "AERB" if a.beam == "photon" else "AERB electrons", "AERB 2.6.14 / 6.2")
    if ds is not None:
        thimble = is_thimble(a.scan)
        if thimble:
            a.warnings.append("surface dose measured with a cylindrical (thimble) chamber is not reliable; use a "
                              "plane-parallel chamber or a diode for surface dose")
        elif thimble is None:
            a.notes.append("detector type unknown: surface dose is reliable only with a plane-parallel chamber "
                           "or a suitable diode")
    q = "Quality"
    if a.beam == "photon":
        mask = z >= a.dmax.depth + 10.0
    else:
        r80 = deepest_crossing(z, p, 80.0, a.dmax.depth)
        mask = (z >= a.dmax.depth) & (z <= (r80 if r80 is not None else a.dmax.depth))
    noise = noise_pct(z, p, mask)
    v.add("noise", "Random noise (1 SD)", noise, "%", q)
    if noise is not None and noise > NOISE_WARN_PCT:
        a.warnings.append(f"noise {noise:.2f} % (> {NOISE_WARN_PCT:g} %)")
    for pos, dev in glitches(z, p, mask):
        a.warnings.append(f"step or spike in the curve near {pos:.1f} mm depth: {dev:+.2f} % of Dmax "
                          "(beam or detector glitch?)")
    spread = reference_spread_pct(a.scan.reference_signal)
    v.add("reference_spread", "Reference chamber spread (max-min)/mean", spread, "%", q)
    if spread is not None and spread > REFERENCE_SPREAD_WARN_PCT:
        a.warnings.append(f"reference chamber varied by {spread:.2f} % during the scan (> {REFERENCE_SPREAD_WARN_PCT:g} %)")
