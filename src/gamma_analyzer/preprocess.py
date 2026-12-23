"""Pre-processing shared by every analysis: ordering, CAX normalisation, noise and stability estimates.

Nothing here smooths or symmetrises the data unless explicitly asked (spec section 4.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CAX_INTERP_WARN_PCT = 0.3  # spec 4.1: quadratic CAX fit vs linear interpolation
NOISE_WARN_PCT = 0.5  # spec 6.3 / 8
REFERENCE_SPREAD_WARN_PCT = 1.0  # spec 8


@dataclass
class Prepared:
    x: np.ndarray
    y: np.ndarray
    warnings: list[str] = field(default_factory=list)


def prepare(positions, values, min_points: int = 5) -> Prepared:
    """Sort by position, average duplicated positions and drop non-finite samples."""
    x = np.asarray(positions, dtype=float)
    y = np.asarray(values, dtype=float)
    warnings: list[str] = []
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.all():
        warnings.append(f"{int((~ok).sum())} non-finite samples removed")
        x, y = x[ok], y[ok]
    if x.size >= 2:
        steps = np.diff(x)
        if not (np.all(steps > 0) or np.all(steps < 0)):
            if np.any(steps == 0) and (np.all(steps >= 0) or np.all(steps <= 0)):
                pass  # monotonic with duplicates: reported below
            else:
                warnings.append("positions were not in scan order; samples sorted by position")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if x.size >= 2 and np.any(np.diff(x) == 0):
        ux, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        sums = np.zeros_like(ux)
        np.add.at(sums, inverse, y)
        warnings.append(f"{int((counts > 1).sum())} duplicated positions averaged")
        x, y = ux, sums / counts
    if x.size < min_points:
        raise ValueError(f"only {x.size} usable samples (at least {min_points} needed)")
    return Prepared(x=x, y=y, warnings=warnings)


@dataclass
class CaxValue:
    """Signal on the central axis used to normalise a profile to 100 %."""

    value: float
    interpolated: float  # linear interpolation at x = 0 (check value)
    difference_pct: float  # 100 * (value - interpolated) / interpolated
    half_window_mm: float
    n_points: int
    method: str
    warnings: list[str] = field(default_factory=list)


def cax_value(x: np.ndarray, y: np.ndarray, half_window: float = 5.0) -> CaxValue:
    """Least-squares quadratic over |x| <= half_window, evaluated at 0 (spec 4.1 step 2)."""
    warnings: list[str] = []
    if not (x[0] <= 0.0 <= x[-1]):
        raise ValueError("the profile does not cover the central axis (x = 0)")
    interp = float(np.interp(0.0, x, y))
    if interp <= 0:
        raise ValueError("the signal on the central axis is not positive")
    hw = half_window
    sel = np.abs(x) <= hw + 1e-9
    while sel.sum() < 5 and hw < 4 * half_window:
        hw *= 1.5
        sel = np.abs(x) <= hw + 1e-9
    if sel.sum() >= 4:
        coef = np.polynomial.polynomial.polyfit(x[sel], y[sel], 2)
        value = float(coef[0])
        method = f"quadratic fit over |x| <= {hw:.3g} mm ({int(sel.sum())} points)"
        if hw > half_window + 1e-9:
            warnings.append(f"CAX fit window widened to +/-{hw:.3g} mm (coarse sampling)")
    else:
        value = interp
        method = "linear interpolation (too few points near the CAX for a fit)"
        warnings.append("too few samples near the central axis for the quadratic fit: interpolated value used")
    diff = 100.0 * (value - interp) / interp
    if abs(diff) > CAX_INTERP_WARN_PCT:
        warnings.append(f"CAX value: fit and interpolation differ by {diff:+.2f} % (noisy or shifted profile)")
    return CaxValue(value=value, interpolated=interp, difference_pct=diff, half_window_mm=hw,
                    n_points=int(sel.sum()), method=method, warnings=warnings)


def interp(x: np.ndarray, y: np.ndarray, at: float) -> float | None:
    """Linear interpolation; None outside the measured range."""
    if at < x[0] - 1e-9 or at > x[-1] + 1e-9:
        return None
    return float(np.interp(at, x, y))


def _windows(values: np.ndarray, size: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(values, size)


def noise_pct(x: np.ndarray, p: np.ndarray, mask: np.ndarray, window: int = 7,
              max_span: float | None = None) -> float | None:
    """Robust estimate of the random noise (1 SD, in the units of ``p``) in the masked region.

    A quadratic is fitted to ``window`` neighbouring samples at their real positions (Savitzky-Golay when they are
    evenly spaced) and subtracted from the middle one. The median absolute deviation of these residuals, each corrected
    for the part of the noise its fit absorbs, is converted to a standard deviation. Fits over more than ``max_span``
    mm are left out, because the curve itself is not quadratic over long stretches (detector arrays). Returns None when
    fewer than ``2*window`` samples remain.
    """
    if x.size < window + 2:
        return None
    half = window // 2
    use = mask[half:-half]
    if max_span is not None:
        use = use & (x[window - 1:] - x[:-window + 1] <= max_span)
    if use.sum() < 2 * window:
        return None
    t = _windows(x, window) - x[half:-half, None]
    t = t / np.abs(t).max(axis=1, keepdims=True)
    design = np.stack([np.ones_like(t), t, t * t], axis=-1)
    weights = np.linalg.pinv(design)[:, 0, :]  # row that gives the fitted value at the middle sample
    smooth = np.einsum("ij,ij->i", weights, _windows(p, window))
    resid = (p[half:-half] - smooth) / np.sqrt(np.maximum(1.0 - weights[:, half], 1e-6))
    resid = resid[use]
    return float(1.4826 * np.median(np.abs(resid - np.median(resid))))


GLITCH_FLOOR_PCT = 0.2
GLITCH_SIGMAS = 8.0


def glitches(x: np.ndarray, p: np.ndarray, mask: np.ndarray, half: int = 6,
             max_span: float | None = None) -> list[tuple[float, float]]:
    """Steps or spikes in a smooth region: list of (position between samples, size in the units of ``p``).

    For every gap between neighbouring samples, ``a + b t + c t^2 + J H(t)`` (H = 1 beyond the gap) is fitted to the
    ``half`` samples on each side, all inside ``mask`` and within ``max_span`` mm; J is the size of a step in the gap
    and is zero for any quadratic curve. Gaps whose step exceeds max(8 x its random error, 0.2) are reported, with the
    random error taken from the robust spread of all steps. A single spike shows up as two adjacent steps of opposite
    sign.
    """
    size = 2 * half
    if x.size < 2 * size:
        return []
    xs = _windows(x, size)
    t = xs - ((xs[:, half - 1] + xs[:, half]) / 2)[:, None]
    span = xs[:, -1] - xs[:, 0]
    u = t / span[:, None]
    design = np.stack([np.ones_like(u), u, u * u, (u > 0).astype(float)], axis=-1)
    kernels = np.linalg.pinv(design)[:, 3, :]
    jumps = np.einsum("ij,ij->i", kernels, _windows(p, size))  # step between samples j+half-1 and j+half
    spread = np.linalg.norm(kernels, axis=1)  # random error of a step per unit of noise
    inside = _windows(mask.astype(int), size).min(axis=1) == 1
    if max_span is not None:
        inside &= span <= max_span
    if inside.sum() < 2 * size:
        return []
    scaled = jumps[inside] / spread[inside]
    sd = 1.4826 * np.median(np.abs(scaled - np.median(scaled)))
    threshold = np.maximum(GLITCH_SIGMAS * sd * spread, GLITCH_FLOOR_PCT)
    flagged = np.nonzero(inside & (np.abs(jumps) > threshold))[0]
    out: list[tuple[float, float]] = []
    group: list[int] = []

    def emit() -> None:
        j = max(group, key=lambda k: abs(jumps[k]))
        out.append((float((x[j + half - 1] + x[j + half]) / 2), float(jumps[j])))

    for j in flagged:
        if group and j - group[-1] > half:
            emit()
            group = []
        group.append(int(j))
    if group:
        emit()
    return out


def reference_spread_pct(reference: np.ndarray | None) -> float | None:
    """(max - min) / mean of the reference (monitor) chamber signal during the scan, in percent."""
    if reference is None or reference.size < 2:
        return None
    ref = reference[np.isfinite(reference)]
    if ref.size < 2 or np.mean(ref) <= 0:
        return None
    return float(100.0 * (ref.max() - ref.min()) / ref.mean())
