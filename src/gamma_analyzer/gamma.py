"""Exact one-dimensional gamma analysis (spec section 6).

For every reference point (x_r, D_r) the gamma value is the smallest normalised distance to the evaluated curve
(Low et al. 1998)::

    Gamma = sqrt( ((x - x_r) / DTA)^2 + ((D(x) - D_r) / dD)^2 ),    gamma(x_r) = min over the evaluated curve

The evaluated curve is taken as piecewise linear between its samples, so the minimum is the exact distance from
the reference point to the nearest *segment* in the normalised (x/DTA, D/dD) plane -- the geometric,
interpolation-free method of Ju et al. (2008) reduced to one dimension. Every segment is searched: there is no
search radius and no resampling step, so the result does not depend on a grid spacing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PASS_EPS = 1e-9  # gamma <= 1 + PASS_EPS passes (absorbs floating-point rounding at exactly gamma = 1)


@dataclass(frozen=True)
class GammaCriteria:
    dose_pct: float = 2.0  # dose-difference criterion, percent
    dta_mm: float = 2.0  # distance-to-agreement criterion, mm
    local: bool = False  # False: dD = dose_pct x normalisation value (global); True: dD = dose_pct x D_r
    threshold_pct: float = 10.0  # reference points below this percentage of the normalisation value are excluded

    def __post_init__(self) -> None:
        if self.dose_pct <= 0 or self.dta_mm <= 0:
            raise ValueError("gamma criteria must be positive")
        if not 0 <= self.threshold_pct < 100:
            raise ValueError("the low-dose threshold must be between 0 and 100 %")

    @property
    def label(self) -> str:
        return (f"{self.dose_pct:g} %/{self.dta_mm:g} mm {'local' if self.local else 'global'}, "
                f"threshold {self.threshold_pct:g} %")

    @property
    def short(self) -> str:
        return f"{self.dose_pct:g}%/{self.dta_mm:g}mm{' L' if self.local else ''}"


@dataclass
class GammaResult:
    criteria: GammaCriteria
    norm_value: float
    x: np.ndarray  # reference positions
    reference: np.ndarray  # reference values
    gamma: np.ndarray  # gamma at each reference point (NaN outside the evaluated range)
    evaluated: np.ndarray  # True where the point counts in the pass rate
    dose_difference: np.ndarray  # evaluated curve minus reference, at the reference positions (NaN outside)
    n_outside: int  # reference points outside the range of the evaluated curve (not evaluated)
    regions: dict[str, tuple[int, float | None]] = field(default_factory=dict)  # name -> (points, pass rate)

    @property
    def n_evaluated(self) -> int:
        return int(self.evaluated.sum())

    @property
    def n_pass(self) -> int:
        return int((self.gamma[self.evaluated] <= 1.0 + PASS_EPS).sum())

    @property
    def pass_rate(self) -> float | None:
        n = self.n_evaluated
        return None if n == 0 else 100.0 * self.n_pass / n

    def _stat(self, fn) -> float | None:
        g = self.gamma[self.evaluated]
        return None if g.size == 0 else float(fn(g))

    @property
    def mean(self) -> float | None:
        return self._stat(np.mean)

    @property
    def median(self) -> float | None:
        return self._stat(np.median)

    @property
    def maximum(self) -> float | None:
        return self._stat(np.max)

    @property
    def p95(self) -> float | None:
        return self._stat(lambda g: np.percentile(g, 95))

    @property
    def failing_intervals(self) -> list[tuple[float, float]]:
        """Runs of consecutive evaluated reference points with gamma > 1, as (first x, last x)."""
        fail = self.evaluated & (self.gamma > 1.0 + PASS_EPS)
        runs: list[tuple[float, float]] = []
        start = None
        for i, bad in enumerate(fail):
            if bad and start is None:
                start = i
            if not bad and start is not None:
                runs.append((float(self.x[start]), float(self.x[i - 1])))
                start = None
        if start is not None:
            runs.append((float(self.x[start]), float(self.x[-1])))
        return runs

    @property
    def max_dose_difference(self) -> float | None:
        dd = self.dose_difference[self.evaluated]
        return None if dd.size == 0 else float(dd[np.argmax(np.abs(dd))])


def _clean(x, d) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    d = np.asarray(d, dtype=float)
    ok = np.isfinite(x) & np.isfinite(d)
    x, d = x[ok], d[ok]
    order = np.argsort(x, kind="stable")
    x, d = x[order], d[order]
    if x.size >= 2 and np.any(np.diff(x) == 0):
        ux, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        sums = np.zeros_like(ux)
        np.add.at(sums, inverse, d)
        x, d = ux, sums / counts
    return x, d


def gamma_1d(x_ref, d_ref, x_eval, d_eval, criteria: GammaCriteria | None = None, norm_value: float | None = None,
             regions=None) -> GammaResult:
    """Exact 1D gamma of an evaluated curve against a reference curve.

    ``norm_value`` is the global normalisation value (the dose that ``dose_pct`` and ``threshold_pct`` refer to);
    by default the largest reference value. Curves normalised to 100 % at the CAX (profiles) or at dmax (depth
    doses) should pass ``norm_value=100``. ``regions`` optionally gives regional pass rates: a function mapping
    reference positions to labels, or an array of labels for the reference points sorted by position.
    """
    crit = criteria or GammaCriteria()
    xr, dr = _clean(x_ref, d_ref)
    xe, de = _clean(x_eval, d_eval)
    if xe.size < 2:
        raise ValueError("the evaluated curve needs at least two points")
    if xr.size < 1:
        raise ValueError("the reference curve is empty")
    norm = float(np.max(np.abs(dr))) if norm_value is None else float(norm_value)
    if norm <= 0:
        raise ValueError("the normalisation value must be positive")

    inside = (xr >= xe[0] - 1e-9) & (xr <= xe[-1] + 1e-9)
    gamma = np.full(xr.shape, np.nan)
    tol_d = crit.dose_pct / 100.0 * (np.maximum(np.abs(dr), 1e-12 * norm) if crit.local else np.full(xr.shape, norm))
    x0, x1, d0, d1 = xe[:-1], xe[1:], de[:-1], de[1:]
    nseg = x0.size
    idx = np.nonzero(inside)[0]
    chunk = max(1, int(2_000_000 // max(nseg, 1)))
    for start in range(0, idx.size, chunk):
        sel = idx[start:start + chunk]
        u0 = (x0[None, :] - xr[sel, None]) / crit.dta_mm
        u1 = (x1[None, :] - xr[sel, None]) / crit.dta_mm
        v0 = (d0[None, :] - dr[sel, None]) / tol_d[sel, None]
        v1 = (d1[None, :] - dr[sel, None]) / tol_d[sel, None]
        eu, ev = u1 - u0, v1 - v0
        t = np.clip(-(u0 * eu + v0 * ev) / (eu * eu + ev * ev), 0.0, 1.0)
        pu, pv = u0 + t * eu, v0 + t * ev
        gamma[sel] = np.sqrt(np.min(pu * pu + pv * pv, axis=1))
    evaluated = inside & (dr >= crit.threshold_pct / 100.0 * norm)
    diff = np.full(xr.shape, np.nan)
    diff[inside] = np.interp(xr[inside], xe, de) - dr[inside]
    result = GammaResult(criteria=crit, norm_value=norm, x=xr, reference=dr, gamma=gamma, evaluated=evaluated,
                         dose_difference=diff, n_outside=int((~inside).sum()))
    if regions is not None:
        labels = np.asarray(regions(xr) if callable(regions) else regions, dtype=object)
        if labels.shape != xr.shape:
            raise ValueError("regions must label every reference point")
        for name in dict.fromkeys(labels.tolist()):
            m = evaluated & (labels == name)
            n = int(m.sum())
            rate = None if n == 0 else 100.0 * float((gamma[m] <= 1.0 + PASS_EPS).sum()) / n
            result.regions[str(name)] = (n, rate)
    return result
