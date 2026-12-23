"""Analytic beam models with exactly known parameters, for the verification tests (spec section 9).

Every "truth" is computed from the continuous model with root finding to ~1e-10 mm, independently of the code
under test.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc

from gamma_analyzer.model import Curve, Modality, Scan, ScanMeta

SQRT2 = np.sqrt(2.0)


def _edge(u, e, s):
    """Smooth field edge: 1 inside |u| < e, 0 outside, erfc penumbra of width s on both sides."""
    return 0.25 * erfc((u - e) / (s * SQRT2)) * erfc((-u - e) / (s * SQRT2))


@dataclass(frozen=True)
class ProfileModel:
    """D(x) = inner(x) * edge(x; e, s) + tail * edge(x; e, 20 mm), optionally tilted and shifted."""

    e: float = 100.0  # half field width at the edge (mm)
    s: float = 3.0  # penumbra width (erfc sigma, mm)
    k2: float = 3.6e-5  # quadratic dome (FFF: positive -> central peak); negative -> rising towards the edges
    k4: float = 0.0
    tail: float = 0.03
    tilt: float = 0.0  # D *= 1 + tilt * x
    shift: float = 0.0

    def __call__(self, x):
        u = np.asarray(x, dtype=float) - self.shift
        inner = 1.0 - self.k2 * u ** 2 + self.k4 * u ** 4
        d = inner * _edge(u, self.e, self.s) + self.tail * _edge(u, self.e, 20.0)
        return d * (1.0 + self.tilt * np.asarray(x, dtype=float))

    # -- truth (continuous model, percent of the value at x = 0) --
    def p(self, x):
        return 100.0 * self(x) / self(0.0)

    def dp(self, x, h=1e-3):
        return (-self.p(x + 2 * h) + 8 * self.p(x + h) - 8 * self.p(x - h) + self.p(x - 2 * h)) / (12 * h)

    def d2p(self, x, h=1e-3):
        return (-self.p(x + 2 * h) + 16 * self.p(x + h) - 30 * self.p(x) + 16 * self.p(x - h) - self.p(x - 2 * h)) / (12 * h * h)

    def crossing(self, level, side):
        """First crossing of `level` walking outward from x = 0."""
        grid = np.linspace(0.0, side * (self.e + 8 * self.s + 60.0), 200001)
        vals = self.p(grid) - level
        i = int(np.nonzero(vals < 0)[0][0])
        return brentq(lambda t: self.p(t) - level, grid[i - 1], grid[i], xtol=1e-12)

    def inflection(self, side):
        """Maximum |dP/dx| near the edge: root of the second derivative."""
        c = side * self.e + self.shift
        grid = np.linspace(c - 4 * self.s, c + 4 * self.s, 4001)
        g = np.abs(self.dp(grid))
        i = int(np.argmax(g))
        return brentq(self.d2p, grid[i - 2], grid[i + 2], xtol=1e-12)

    def symmetry(self, a):
        t = np.linspace(0.0, a, 200001)
        left, right = self.p(-t), self.p(t)
        return 100.0 * float(np.max(np.maximum(left / right, right / left)))

    def flatness(self, a):
        t = np.linspace(-a, a, 400001)
        v = self.p(t)
        return 100.0 * float(v.max() / v.min())


def fff_model(**kw) -> ProfileModel:
    return ProfileModel(**kw)


def flat_model(**kw) -> ProfileModel:
    base = dict(e=100.0, s=2.5, k2=-1.5e-6, k4=2.0e-10, tail=0.02)
    base.update(kw)
    return ProfileModel(**base)


def profile_scan(model, step=1.0, half_range=None, noise=0.0, rng=None, fff=True, field=200.0, depth=100.0,
                 ssd=900.0, curve=Curve.INPLANE, offset=0.0) -> Scan:
    half_range = half_range or model.e + 40.0
    x = np.arange(-half_range, half_range + 1e-9, step) + offset
    y = model(x)
    if noise:
        y = y * (1.0 + noise / 100.0 * (rng or np.random.default_rng(0)).standard_normal(x.size))
    meta = ScanMeta(modality=Modality.PHOTON, energy=6.0, fff=fff, field_inplane_mm=field, field_crossplane_mm=field,
                    depth_mm=depth, ssd_mm=ssd, sad_mm=1000.0)
    return Scan(curve=curve, positions=x, values=y, meta=meta, source="synthetic")


# -- depth-dose models ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PhotonPDD:
    beta: float = 0.27  # build-up (1/mm)
    mu: float = 0.0028  # attenuation (1/mm)
    f: float = 1000.0  # SSD (mm)

    def __call__(self, z):
        z = np.asarray(z, dtype=float)
        return (1 - np.exp(-self.beta * z) * 0.75) * np.exp(-self.mu * z) * (self.f / (self.f + z)) ** 2

    def dmax(self):
        g = lambda z: (self(z + 1e-5) - self(z - 1e-5)) / 2e-5
        zz = np.linspace(0.5, 80, 80001)
        i = int(np.argmax(self(zz)))
        return brentq(g, zz[i - 10], zz[i + 10], xtol=1e-12)

    def pdd(self, z):
        return 100.0 * self(z) / self(self.dmax())


@dataclass(frozen=True)
class ElectronPDD:
    """Build-up, erfc fall-off around R, bremsstrahlung tail falling linearly."""

    r: float = 40.0  # depth of the fall-off centre (mm)
    s: float = 4.0  # fall-off width (mm)
    surface: float = 0.8
    b: float = 6.0  # build-up length (mm)
    tail: float = 0.02  # bremsstrahlung level relative to the peak
    tail_slope: float = 0.002  # fractional decrease per mm

    def tail_line(self, z):
        return self.tail * (1.0 - self.tail_slope * np.asarray(z, dtype=float))

    def __call__(self, z):
        z = np.asarray(z, dtype=float)
        build = self.surface + (1 - self.surface) * (1 - np.exp(-z / self.b))
        return build * 0.5 * erfc((z - self.r) / (self.s * SQRT2)) + self.tail_line(z) * 0.5 * erfc(
            (self.r - z) / (3 * self.s * SQRT2)) + self.tail_line(z) * 0.5 * erfc((z - self.r) / (3 * self.s * SQRT2))

    def zmax(self):
        zz = np.linspace(0.0, self.r, 400001)
        return float(zz[np.argmax(self(zz))])

    def pdd(self, z):
        return 100.0 * self(z) / self(self.zmax())

    def depth_at(self, level):
        zm = self.zmax()
        zz = np.linspace(zm, self.r + 8 * self.s, 400001)
        v = self.pdd(zz) - level
        i = int(np.nonzero(v < 0)[0][0])
        return brentq(lambda t: self.pdd(t) - level, zz[i - 1], zz[i], xtol=1e-12)

    def rp(self):
        """Tangent at the steepest descent intersected with the tail line (both in percent of the maximum)."""
        zz = np.linspace(self.zmax() + 1, self.r + 3 * self.s, 200001)
        g = np.gradient(self.pdd(zz), zz)
        i = int(np.argmin(g))
        z0, p0, s0 = zz[i], self.pdd(zz[i]), g[i]
        dmax_val = self(self.zmax())
        a = 100.0 * self.tail / dmax_val
        b = -100.0 * self.tail * self.tail_slope / dmax_val
        return (a - p0 + s0 * z0) / (s0 - b)


def depth_scan(model, step=1.0, depth=300.0, noise=0.0, rng=None, modality=Modality.PHOTON, energy=6.0, fff=False,
               field=100.0, ssd=1000.0) -> Scan:
    z = np.arange(0.0, depth + 1e-9, step)
    y = model(z)
    if noise:
        y = y * (1.0 + noise / 100.0 * (rng or np.random.default_rng(0)).standard_normal(z.size))
    meta = ScanMeta(modality=modality, energy=energy, fff=fff if modality is Modality.PHOTON else None,
                    field_inplane_mm=field, field_crossplane_mm=field, ssd_mm=ssd, sad_mm=1000.0)
    return Scan(curve=Curve.PDD, positions=z, values=y, meta=meta, source="synthetic")


def cut(scan: Scan, lo: float = -np.inf, hi: float = np.inf) -> Scan:
    """The part of a scan between two positions, as if the tank had been too small or the scan had been stopped."""
    keep = (scan.positions >= lo) & (scan.positions <= hi)
    reference = None if scan.reference_signal is None else scan.reference_signal[keep]
    return replace(scan, positions=scan.positions[keep], values=scan.values[keep], reference_signal=reference)


# -- writers (tests of the readers and of the command line) ----------------------------------------------------------
_CURVE_NAMES = {Curve.PDD: "PDD", Curve.INPLANE: "INPLANE_PROFILE", Curve.CROSSPLANE: "CROSSPLANE_PROFILE",
                Curve.DIAGONAL: "DIAGONAL_PROFILE", Curve.PROFILE: "INPLANE_PROFILE"}


def mcc_text(scans, date="05-Jan-2026 08:30:00") -> str:
    """A minimal PTW mcc file holding ``scans`` (meta data from each scan)."""
    lines = ["BEGIN_SCAN_DATA", "\tFORMAT=CC-Export V1.9"]
    for n, s in enumerate(scans, start=1):
        m = s.meta
        lines.append(f"\tBEGIN_SCAN  {n}")
        items = {
            "MEAS_DATE": date,
            "LINAC": m.machine or "TestLinac",
            "MODALITY": "E" if m.modality is Modality.ELECTRON else "X",
            "ISOCENTER": f"{m.sad_mm or 1000.0:.2f}",
            "ENERGY": f"{m.energy:.2f}" if m.energy is not None else None,
            "SSD": f"{m.ssd_mm:.2f}" if m.ssd_mm is not None else None,
            "FIELD_INPLANE": f"{m.field_inplane_mm:.2f}" if m.field_inplane_mm is not None else None,
            "FIELD_CROSSPLANE": f"{m.field_crossplane_mm:.2f}" if m.field_crossplane_mm is not None else None,
            "FILTER": None if m.fff is None else ("FFF" if m.fff else "FF"),
            "DETECTOR": m.detector_type or "THIMBLE_CHAMBER",
            "DETECTOR_NAME": m.detector or "Test chamber",
            "SCAN_CURVETYPE": _CURVE_NAMES[s.curve],
            "SCAN_DEPTH": f"{m.depth_mm:.2f}" if s.curve.is_profile and m.depth_mm is not None else None,
        }
        lines += [f"\t\t{k}={v}" for k, v in items.items() if v is not None]
        lines.append("\t\tBEGIN_DATA")
        lines += [f"\t\t\t{x:.2f}\t\t{y:.6E}" for x, y in zip(s.positions, s.values, strict=True)]
        lines += ["\t\tEND_DATA", f"\tEND_SCAN  {n}"]
    lines.append("END_SCAN_DATA")
    return "\n".join(lines) + "\n"


def write_mcc(path, scans, date="05-Jan-2026 08:30:00"):
    from pathlib import Path

    Path(path).write_text(mcc_text(scans, date), encoding="utf-8")
    return path
