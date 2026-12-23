"""Edge detection: level crossings, derivative inflection points and the Hill (4PL) fit of NCS Report 33.

Conventions: ``side = -1`` is the left edge (x < 0), ``side = +1`` the right edge. Positions are in mm, the profile
``p`` in percent of the central-axis value.
"""

from __future__ import annotations

import warnings as _warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

HILL_DERIVATIVE_WARN_MM = 0.4  # Hill vs local cubic IP; the Hill IP sits ~0.15 mm inside an erfc-shaped edge
# A field edge: within EDGE_REACH_MM further out the dose falls below EDGE_DROP x its value. Public profiles: at most 0.58
# at real edges (40x40, 30 cm deep), at least 0.94 on the slope of an FFF profile inside the field (METHODS.md 2.5).
EDGE_DROP, EDGE_REACH_MM = 0.7, 10.0


SPLINE_HALF = 4  # samples on each side of the bracketing interval used by the local spline


def _refine(x: np.ndarray, y: np.ndarray, level: float, k: int, linear: float) -> float:
    """Crossing of ``level`` inside [x[k], x[k+1]] on a local cubic spline (up to 4 samples on each side).

    Linear interpolation cuts the corner where the curve bends (FFF shoulders near X60, the toe near 20 %): up to
    0.3-0.6 mm at 2-3 mm sampling on analytic profiles. The local spline keeps this within 0.06 mm (METHODS.md).
    Falls back to the linear value when the samples do not bracket the level.
    """
    if not (0 <= k < x.size - 1):
        return linear
    fa, fb = float(y[k] - level), float(y[k + 1] - level)
    if fa == 0.0:
        return float(x[k])
    if fb == 0.0:
        return float(x[k + 1])
    lo, hi = max(0, k - SPLINE_HALF + 1), min(x.size, k + SPLINE_HALF + 1)
    if fa * fb > 0 or hi - lo < 4:
        return linear
    spline = CubicSpline(x[lo:hi], y[lo:hi])
    return float(brentq(lambda t: float(spline(t)) - level, float(x[k]), float(x[k + 1]), xtol=1e-10))


def crossing(x: np.ndarray, y: np.ndarray, level: float, side: int, start: float = 0.0,
             linear: bool = False) -> float | None:
    """First crossing of ``level`` walking outward from ``start``.

    The crossing is bracketed between samples and located on a local cubic spline (``linear=True``: straight
    line between the two samples). Returns None when the curve at ``start`` is already below the level or never
    falls below it on that side.
    """
    if not (x[0] <= start <= x[-1]):
        return None
    y0 = float(np.interp(start, x, y))
    if y0 < level:
        return None
    if side > 0:
        idx = np.nonzero(x > start)[0]
    else:
        idx = np.nonzero(x < start)[0][::-1]
    xs = np.concatenate(([start], x[idx]))
    ys = np.concatenate(([y0], y[idx]))
    below = np.nonzero(ys < level)[0]
    if below.size == 0:
        return None
    j = int(below[0])
    x1, x2, y1, y2 = xs[j - 1], xs[j], ys[j - 1], ys[j]
    lin = float(x1 + (level - y1) * (x2 - x1) / (y2 - y1))
    if linear:
        return lin
    k = int(idx[j - 1]) - 1 if side > 0 else int(idx[j - 1])
    return _refine(x, y, level, k, lin)


def deepest_crossing(x: np.ndarray, y: np.ndarray, level: float, after: float, linear: bool = False) -> float | None:
    """Deepest point beyond ``after`` where the curve falls from >= level to < level (depth-dose R-levels)."""
    idx = np.nonzero((y[:-1] >= level) & (y[1:] < level) & (x[1:] > after))[0]
    if idx.size == 0:
        return None
    j = int(idx[-1])
    x1, x2, y1, y2 = x[j], x[j + 1], y[j], y[j + 1]
    lin = float(x1 + (level - y1) * (x2 - x1) / (y2 - y1))
    return lin if linear else _refine(x, y, level, j, lin)


@dataclass
class DerivativeEdge:
    position: float
    slope: float  # dP/dx at the maximum-gradient point, %/mm (signed)


def _at_edge(x: np.ndarray, p: np.ndarray, side: int) -> np.ndarray:
    """True for the samples from which the dose falls as steeply as at a field edge (see EDGE_DROP)."""
    u, v = (x, p) if side > 0 else (-x[::-1], p[::-1])
    out = np.zeros(u.size, dtype=bool)
    ends = np.maximum(np.searchsorted(u, u + EDGE_REACH_MM, side="right"), np.arange(u.size) + 2)  # at least one sample
    for i in range(u.size - 1):
        out[i] = v[i + 1:ends[i]].min() < EDGE_DROP * v[i]
    return out if side > 0 else out[::-1]


def derivative_inflection(x: np.ndarray, p: np.ndarray, side: int, start: float = 0.0) -> DerivativeEdge | None:
    """Maximum |dP/dx| on one side (central differences), refined by a parabola through the 3 neighbouring values.

    None when the scan does not cover the field edge: the steepest point of what was measured then lies in the field or at
    the end of the scan, and says nothing about the field size.
    """
    g = np.gradient(p, x)
    score = -side * g  # rising edge on the left (g > 0), falling on the right (g < 0)
    outside = x > start if side > 0 else x < start
    if outside.sum() < 3:
        return None
    idx = np.nonzero(outside & _at_edge(x, p, side))[0]
    if idx.size == 0:
        return None
    i = int(idx[np.argmax(score[idx])])
    further = (side * (x - x[i]) > 0) & (side * (x - x[i]) <= EDGE_REACH_MM)
    if score[i] <= 0 or score[further].max(initial=0.0) > score[i]:  # still steeper further out: the scan ends in the edge
        return None
    pos, best = float(x[i]), float(score[i])
    if 0 < i < x.size - 1:
        xs = x[i - 1:i + 2] - x[i]
        c2, c1, c0 = np.polyfit(xs, score[i - 1:i + 2], 2)
        if c2 < 0:
            dx = float(np.clip(-c1 / (2 * c2), xs[0], xs[2]))
            pos, best = float(x[i] + dx), float(c0 + c1 * dx + c2 * dx * dx)
    return DerivativeEdge(position=pos, slope=-side * best)


def hill(u, a, b, c, d):
    """NCS-33 Hill function ``F(u) = d + a / (1 + (u/b)^c)`` (u > 0, mirrored for the left edge)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return d + a / (1.0 + np.power(u / b, c))


def hill_inflection(b: float, c: float) -> float:
    """Inflection point of the Hill function: ``u = b ((c - 1)/(c + 1))^(1/c)`` (c > 1)."""
    return b * ((c - 1.0) / (c + 1.0)) ** (1.0 / c)


@dataclass
class HillFit:
    position: float  # inflection point, mm (signed)
    rdv: float  # fitted value at the inflection point, % of CAX
    slope: float  # |dP/dx| at the inflection point, %/mm
    params: tuple[float, float, float, float]  # a, b, c, d in the mirrored coordinate u = side * x
    rms: float  # residual RMS, %
    n_points: int
    window: tuple[float, float]  # x-range of the fitted samples, mm
    inside: bool  # inflection point within the fitted samples


def fit_hill(x: np.ndarray, p: np.ndarray, side: int, guess: float, half_window: float = 8.0,
             min_points: int = 8) -> HillFit | None:
    """Fit the Hill function to the samples within ``half_window`` of ``guess`` (widened until ``min_points``)."""
    from scipy.optimize import curve_fit

    u = side * x
    u0 = side * guess
    if u0 <= 0:
        return None
    hw = half_window
    sel = (np.abs(u - u0) <= hw + 1e-9) & (u > 0)
    while sel.sum() < min_points and hw < 5 * half_window:
        hw += 0.5 * half_window
        sel = (np.abs(u - u0) <= hw + 1e-9) & (u > 0)
    if sel.sum() < 5:
        return None
    order = np.argsort(u[sel])
    uu, pp = u[sel][order], p[sel][order]
    a0 = max(float(pp.max() - pp.min()), 1e-3)
    d0 = float(pp.min())
    s0 = float(np.max(np.abs(np.gradient(pp, uu))))
    c0 = float(np.clip(4.0 * u0 * s0 / a0, 2.0, 5e3))
    p0 = [a0, u0, c0, d0]
    top = float(max(abs(pp.max()), 1.0))
    lower = [1e-6, max(uu.min() - 2 * hw, 1e-3), 1.0 + 1e-6, -2.0 * top]
    upper = [20.0 * top, uu.max() + 2 * hw, 1e5, 2.0 * top]
    p0 = list(np.clip(p0, np.array(lower) + 1e-9, np.array(upper) - 1e-9))
    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            popt, _ = curve_fit(hill, uu, pp, p0=p0, bounds=(lower, upper), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    a, b, c, d = (float(v) for v in popt)
    if not np.all(np.isfinite(popt)) or c <= 1.0:
        return None
    u_ip = hill_inflection(b, c)
    rdv = float(hill(u_ip, a, b, c, d))
    slope = a * (c * c - 1.0) / (4.0 * c * u_ip)
    resid = hill(uu, a, b, c, d) - pp
    rms = float(np.sqrt(np.mean(resid ** 2)))
    xs = side * uu
    return HillFit(position=side * u_ip, rdv=rdv, slope=float(slope), params=(a, b, c, d), rms=rms,
                   n_points=int(uu.size), window=(float(xs.min()), float(xs.max())),
                   inside=bool(uu.min() <= u_ip <= uu.max()))


@dataclass
class CubicFit:
    position: float  # inflection point (second derivative of the cubic = 0), mm
    value: float  # cubic at the inflection point, % of CAX
    slope: float  # |first derivative| of the cubic there, %/mm
    half_window: float  # mm
    n_points: int
    inside: bool


def edge_width(p_at: float, slope: float) -> float:
    """Width parameter of a penumbra: sigma of an erfc edge with the same height and maximum gradient.

    For an edge falling from about 2 x RDV to 0 with maximum gradient ``slope``: sigma = 2 RDV / (slope sqrt(2 pi)).
    """
    return 2.0 * p_at / (slope * np.sqrt(2.0 * np.pi))


def fit_cubic_inflection(x: np.ndarray, p: np.ndarray, guess: float, half_window: float, min_points: int = 7,
                         iterations: int = 3) -> CubicFit | None:
    """Inflection point of a least-squares cubic through the samples within ``half_window`` of the estimate.

    The window is re-centred on each new estimate. Exact for any curve that is cubic around its inflection, and
    within 0.05 mm of the maximum gradient on smooth analytic edges sampled at up to 2 mm (docs/METHODS.md).
    """
    centre = guess
    hw = half_window
    for _ in range(iterations):
        hw = half_window
        sel = np.abs(x - centre) <= hw + 1e-9
        while sel.sum() < min_points and hw < 5 * half_window:
            hw += 0.25 * half_window
            sel = np.abs(x - centre) <= hw + 1e-9
        if sel.sum() < 5:
            return None
        t = x[sel] - centre
        c0, c1, c2, c3 = np.polynomial.polynomial.polyfit(t, p[sel], 3)
        if c3 == 0:
            return None
        ti = -c2 / (3.0 * c3)
        if not (t.min() <= ti <= t.max()):
            return CubicFit(position=float(centre + ti), value=float("nan"), slope=float("nan"), half_window=hw,
                            n_points=int(sel.sum()), inside=False)
        centre = centre + ti
    value = c0 + c1 * ti + c2 * ti ** 2 + c3 * ti ** 3
    slope = abs(c1 + 2 * c2 * ti + 3 * c3 * ti ** 2)
    return CubicFit(position=float(centre), value=float(value), slope=float(slope), half_window=float(hw),
                    n_points=int(sel.sum()), inside=True)


@dataclass
class Edge:
    """Inflection point of one penumbra, as used for the AERB FFF analysis."""

    side: int
    position: float | None
    method: str  # "cubic", "hill" or "derivative"
    rdv: float | None  # P at the IP (% of CAX), from the curve fitted by the method used
    rdv_interpolated: float | None
    slope: float | None  # |dP/dx| at the IP, %/mm
    derivative_position: float | None
    cubic_position: float | None = None
    hill: HillFit | None = None
    warnings: list[str] = field(default_factory=list)


METHODS = ("hill", "cubic", "derivative")
HILL_ROUNDS = 5  # two are enough on every public profile


def _centred_hill(x: np.ndarray, p: np.ndarray, side: int, guess: float, half_window: float, min_points: int) -> HillFit | None:
    """Hill fit in a window around the fitted inflection point itself.

    The first window lies around the steepest sample. One odd sample beside the edge can put that several mm off, and an
    off-centre window moves the inflection point (up to 0.5 mm on an analytic edge, 0.1 mm in a published scan).
    """
    fit = fit_hill(x, p, side, guess, half_window=half_window, min_points=min_points)
    for _ in range(HILL_ROUNDS):
        if fit is None or not fit.inside:
            break
        again = fit_hill(x, p, side, fit.position, half_window=half_window, min_points=min_points)
        if again is None or not again.inside or again.window == fit.window:
            break
        fit = again
    return fit


def inflection_point(x: np.ndarray, p: np.ndarray, side: int, method: str = "hill", half_window: float = 8.0,
                     min_points: int = 8) -> Edge:
    """Inflection point (maximum gradient, AERB "mathematical definition") of the penumbra on one side.

    ``hill`` (default): NCS-33 Hill fit over ``half_window``, the most reproducible on measured profiles (its IP sits
    ~0.15 mm inside an erfc-shaped edge); ``cubic``: local cubic over +/-1 edge width around the steepest sample,
    within 0.05 mm of the true maximum gradient on analytic edges; ``derivative``: maximum of the central-difference
    gradient, refined by a parabola (noisy). Hill and cubic are both computed and must agree within
    HILL_DERIVATIVE_WARN_MM.
    """
    if method not in METHODS:
        raise ValueError(f"edge method must be one of {METHODS}")
    name = "left" if side < 0 else "right"
    deriv = derivative_inflection(x, p, side)
    if deriv is None:
        end = 0 if side < 0 else -1
        return Edge(side=side, position=None, method=method, rdv=None, rdv_interpolated=None, slope=None,
                    derivative_position=None,
                    warnings=[f"the {name} field edge is not in the scan, which ends at {x[end]:+.1f} mm with "
                              f"{p[end]:.1f} %: no inflection point, field size or symmetry"])
    warnings: list[str] = []
    p_d = float(np.interp(deriv.position, x, p))
    width = edge_width(p_d, abs(deriv.slope))
    cubic = fit_cubic_inflection(x, p, deriv.position, float(np.clip(width, 2.0, 10.0)))
    hill = _centred_hill(x, p, side, cubic.position if cubic is not None and cubic.inside else deriv.position,
                         half_window, min_points)
    cubic_ok = cubic is not None and cubic.inside
    hill_ok = hill is not None and hill.inside
    if cubic_ok and hill_ok and abs(cubic.position - hill.position) > HILL_DERIVATIVE_WARN_MM:
        warnings.append(f"{name} inflection point: cubic {cubic.position:.2f} mm and Hill fit {hill.position:.2f} mm "
                        f"differ by {abs(cubic.position - hill.position):.2f} mm")
    common = dict(side=side, derivative_position=deriv.position, cubic_position=cubic.position if cubic_ok else None,
                  hill=hill if hill_ok else None)
    if method == "cubic" and cubic_ok:
        return Edge(position=cubic.position, method="cubic", rdv=cubic.value,
                    rdv_interpolated=float(np.interp(cubic.position, x, p)), slope=cubic.slope, warnings=warnings,
                    **common)
    if method == "hill" and hill_ok:
        return Edge(position=hill.position, method="hill", rdv=hill.rdv,
                    rdv_interpolated=float(np.interp(hill.position, x, p)), slope=hill.slope, warnings=warnings,
                    **common)
    if method != "derivative":
        warnings.append(f"{name} inflection point: {method} fit failed, maximum-gradient position used")
    return Edge(position=deriv.position, method="derivative", rdv=p_d, rdv_interpolated=p_d, slope=abs(deriv.slope),
                warnings=warnings, **common)
