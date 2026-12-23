"""A second calculation of the beam parameters, written separately, next to the results of gamma_analyzer.

The calculation uses numpy and scipy and nothing of gamma_analyzer: its own readers for PTW mcc and w2CAD files, its own
interpolation (shape-preserving cubic instead of a local spline) and its own fits. Both follow the same definitions: AERB's
2012 guideline for un-flat beams and its QA format, the areas of IEC 60976, the Hill function of NCS Report 33.

    python tools/second_calculation.py                    # all of tests/data/public (tools/fetch_public_data.py)
    python tools/second_calculation.py my_scans file.mcc  # your own files or folders

Not compared: diagonal, oblique and off-axis profiles, and other file formats.
"""

from __future__ import annotations

import math
import re
import sys
import warnings
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, least_squares
from scipy.special import expit

FFF_IN_NAME = re.compile(r"FFF|MeasuredGB", re.IGNORECASE)  # Varian's files say it in the name only (MeasuredGB: Halcyon)
# Largest difference accepted without an explanation, chosen before the first comparison (mm or %)
LIMITS = {"ip_left": 0.05, "ip_right": 0.05, "ip_separation": 0.05, "penumbra_left": 0.2, "penumbra_right": 0.2,
          "r50": 0.05, "dmax": 0.5, "r100": 0.5}
LIMIT = 0.1
COARSE_MM = 2.0  # larger steps leave the shape of a penumbra open: any two ways to interpolate differ
Result = dict[str, "float | None"]


@dataclass
class Raw:
    """One scan as the file gives it."""

    number: int
    curve: str  # pdd | in | cross
    electron: bool
    fff: bool
    wedged: bool
    size: float | None  # nominal field size along the scan, mm
    points: np.ndarray  # position or depth in mm, signal


# -- files ------------------------------------------------------------------------------------------------------------
def _number(text: str | None) -> float | None:
    try:
        return float(text or "")
    except ValueError:
        return None


def read_mcc(text: str, name: str) -> Iterator[Raw]:
    for k, block in enumerate(re.findall(r"BEGIN_SCAN +\d+(.*?)END_SCAN +\d+", text, re.S), 1):
        head, _, data = block.partition("BEGIN_DATA")
        m = dict(re.findall(r"^\s*([A-Z_0-9]+)=(.*?)\s*$", head, re.M))
        curve = {"PDD": "pdd", "INPLANE_PROFILE": "in", "CROSSPLANE_PROFILE": "cross"}.get(m.get("SCAN_CURVETYPE", ""))
        offsets = [_number(m.get(f"{a}_{b}")) or 0.0 for a in ("SCAN_OFFAXIS", "COLL_OFFSET") for b in ("INPLANE", "CROSSPLANE")]
        if curve is None or max(map(abs, offsets)) > 1.0:
            continue
        rows = [line.replace("#", " ").split()[:2] for line in data.split("END_DATA")[0].splitlines() if line.strip()]
        yield Raw(k, curve, m.get("MODALITY", "").upper().startswith("E"),
                  "FFF" in m.get("FILTER", name if _number(m.get("ENERGY")) else ""), bool(_number(m.get("WEDGE_ANGLE"))),
                  _number(m.get("FIELD_INPLANE" if curve == "in" else "FIELD_CROSSPLANE")),
                  np.array([[_number(v) for v in row] for row in rows], dtype=float).reshape(-1, 2))


def read_w2cad(text: str, name: str) -> Iterator[Raw]:
    for k, block in enumerate(re.findall(r"\$STOM(.*?)\$ENOM", text, re.S | re.I), 1):
        m = {key.upper(): value.strip() for key, value in re.findall(r"^%(\w+) *(.*)$", block, re.M)}
        p = np.array([[float(v) for v in t.split()[:4]] for t in re.findall(r"<([^>]*)>", block)], dtype=float).reshape(-1, 4)
        if not len(p):
            continue
        travel = np.ptp(p[:, :3], axis=0)
        axis = int(np.argmax(travel))  # the axis that moves: X cross-plane, Y in-plane, Z depth
        second = np.sort(travel)[1]
        off_axis = max(abs(np.median(p[:, i])) for i in (0, 1) if i != axis)
        if second >= min(5.0, 0.5 * max(travel[axis], 1e-9)) or (axis != 2 and off_axis > 1.0):
            continue
        sizes = [_number(v) for v in re.split(r"[*xX]", m.get("FLSZ", "x"))]
        yield Raw(k, ("cross", "in", "pdd")[axis], m.get("BMTY", "").upper().startswith("ELE"), bool(FFF_IN_NAME.search(name)),
                  bool(_number(m.get("WDGL"))) or m.get("TYPE", "").upper().startswith("W"),
                  sizes[0] if axis == 1 else sizes[-1], p[:, [axis, 3]])


# -- calculation ------------------------------------------------------------------------------------------------------
def _clean(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = points[np.isfinite(points).all(axis=1)]
    x, where = np.unique(points[:, 0], return_inverse=True)
    return x, np.bincount(where, points[:, 1]) / np.bincount(where)


def _outward(f: PchipInterpolator, x: np.ndarray, level: float, side: int) -> float | None:
    """First place where the curve falls below the level, going outward from the beam axis."""
    end = x[-1] if side > 0 else x[0]
    t = np.linspace(0.0, end, max(int(abs(end) / 0.05), 2))
    below = np.nonzero(f(t) < level)[0]
    if not len(below) or below[0] == 0:
        return None
    return float(brentq(lambda u: float(f(u)) - level, t[below[0] - 1], t[below[0]], xtol=1e-9))


def _hill(u: np.ndarray, q: np.ndarray, at: float, slope: float) -> tuple[float, float]:
    """Hill function of NCS-33 through the samples: inflection point and dose there."""
    logs, bottom, height = np.log(u), q.min(), np.ptp(q)

    def dose(v, log_u):
        return v[0] + v[1] * expit(-v[3] * (log_u - v[2]))

    fit = least_squares(lambda v: dose(v, logs) - q, [bottom, height, math.log(at), 4 * slope / max(height, 1e-9) * at],
                        x_scale=[10, 10, 0.01, 10], xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=4000)
    c = fit.x[3]
    ip = math.exp(fit.x[2]) * ((c - 1) / (c + 1)) ** (1 / c)
    return ip, float(dose(fit.x, math.log(ip)))


def _inflection(x: np.ndarray, p: np.ndarray, side: int) -> tuple[float, float]:
    """Inflection point of the Hill function fitted to the samples within 8 mm of that point (found by repetition)."""
    u, q = (x, p) if side > 0 else (-x[::-1], p[::-1])
    gradient = np.gradient(q, u)
    outside = np.nonzero(u > 5)[0]
    i = int(outside[np.argmin(gradient[outside])])
    at, used, dose = float(u[i]), None, 0.0
    for _ in range(12):
        reach = 8.0
        while (np.abs(u - at) <= reach).sum() < 8:
            reach *= 1.25
        window = np.abs(u - at) <= reach
        if used is not None and (window == used).all():
            break
        used = window
        at, dose = _hill(u[window], q[window], at, abs(float(gradient[i])))
    return side * at, dose


def _iec_margin(field: float) -> float:
    """IEC 60976: the flattened area ends 1 cm before the edge (5-10 cm), a tenth of the field (to 30 cm), or 3 cm."""
    return 10.0 if field <= 100 else 0.1 * field if field <= 300 else 30.0


def profile(s: Raw) -> Result:
    x, y = _clean(s.points)
    if len(x) < 5 or x[0] >= 0 or x[-1] <= 0 or np.interp(0, x, y) <= 0:
        return {}
    rough = PchipInterpolator(x, 100 * y / np.interp(0, x, y))
    edges = [_outward(rough, x, 50, side) for side in (-1, 1)]
    if None in edges:
        return {}
    reach = min(5.0, 0.1 * (edges[1] - edges[0]))  # dose on the axis: parabola through the middle of the field
    near = np.argsort(np.abs(x))[:max(5, int((np.abs(x) <= reach).sum()))]
    p = 100 * y / np.polynomial.Polynomial.fit(x[near], y[near], 2)(0.0)
    f = PchipInterpolator(x, p)

    def places(level: float) -> list[float | None]:
        return [_outward(f, x, level, side) for side in (-1, 1)]

    left, right = places(50)
    out: Result = {"width50": right - left, "centre50": (left + right) / 2}
    if s.wedged and not s.electron:
        return out

    def area(width: float) -> float | None:
        return width / 2 - _iec_margin(max(width, 50.0)) if s.size and s.size >= 50 else None

    unflat = s.fff and not s.electron
    if unflat and s.size and s.size < 100:  # AERB 2(c): a small field that is flat within 3 % counts as flattened
        half = area(right - left)
        q = f(np.linspace(-half, half, 10001)) if half else np.ones(1)
        unflat = 100 * np.ptp(q) / (q.max() + q.min()) > 3
    if unflat:
        (left, rdv_left), (right, rdv_right) = _inflection(x, p, -1), _inflection(x, p, 1)
        out |= {"ip_left": left, "ip_right": right, "ip_separation": right - left, "rdv_left": rdv_left, "rdv_right": rdv_right}
        levels = {-1: (1.6 * rdv_left, 0.4 * rdv_left), 1: (1.6 * rdv_right, 0.4 * rdv_right)}
        for level in (90, 75, 60):
            a, b = places(level)
            if a is not None and b is not None:
                out |= {f"x{level}_width": b - a, f"x{level}_left": -a, f"x{level}_right": b}
    else:
        levels = {-1: (80, 20), 1: (80, 20)}
    for side, name in ((-1, "left"), (1, "right")):
        high, low = (_outward(f, x, level, side) for level in levels[side])
        out[f"penumbra_{name}"] = None if high is None or low is None else abs(low - high)
    half = area(right - left)
    if half and not s.electron:
        t = np.linspace(0, half, 10001)
        a, b = f(t), f(-t)
        out["symmetry"] = float(100 * np.max(np.maximum(a / b, b / a)))
        if not unflat:
            out["flatness"] = float(100 * max(a.max(), b.max()) / min(a.min(), b.min()))
    return out


def depth_dose(s: Raw) -> Result:
    z, y = _clean(s.points[s.points[:, 0] >= 0])
    if len(z) < 8:
        return {}
    top = int(np.argmax(y))
    lo = hi = top
    while lo > 0 and y[lo - 1] >= 0.95 * y[top]:
        lo -= 1
    while hi < len(y) - 1 and y[hi + 1] >= 0.95 * y[top]:
        hi += 1
    while hi - lo + 1 < min(9, len(z)):
        lo, hi = max(lo - 1, 0), min(hi + 1, len(z) - 1)
    t = np.linspace(z[lo], z[hi], 20001)
    peak = np.polynomial.Chebyshev.fit(z[lo:hi + 1], y[lo:hi + 1], 4)(t)
    k = int(np.argmax(peak))
    dmax, highest = (float(z[top]), y[top]) if k in (0, 20000) else (float(t[k]), peak[k])
    f = PchipInterpolator(z, 100 * y / highest)
    if s.electron:
        out: Result = {"r100": dmax}
        t = np.linspace(z[-1], dmax, 40001)
        for level in (90, 80, 50):
            above = np.nonzero(f(t) >= level)[0]
            if len(above) and above[0] > 0:
                out[f"r{level}"] = float(brentq(lambda u, v=level: float(f(u)) - v, t[above[0]], t[above[0] - 1], xtol=1e-9))
        return out
    out = {"dmax": dmax} | {f"pdd{depth}": float(f(depth)) for depth in (50, 100, 200) if z[-1] >= depth}
    if "pdd200" in out:
        out["pdd20_10"] = out["pdd200"] / out["pdd100"]
    return out


def calculate(path: Path) -> list[tuple[Raw, Result]]:
    """Every scan of a file that this script can evaluate."""
    data = path.read_bytes()
    text = data.decode("utf-8-sig") if data[:3] == b"\xef\xbb\xbf" else data.decode("latin-1")
    if "BEGIN_SCAN_DATA" in text[:400]:
        scans = read_mcc(text, path.name)
    elif "$STOM" in text[:3000]:
        scans = read_w2cad(text, path.name + str(path.parent))
    else:
        return []
    return [(s, depth_dose(s) if s.curve == "pdd" else profile(s)) for s in scans]


# -- comparison -------------------------------------------------------------------------------------------------------
def main(arguments: list[str]) -> int:
    from gamma_analyzer import analyze, read_file

    warnings.filterwarnings("ignore")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    roots = [Path(a) for a in arguments] or [Path(__file__).resolve().parents[1] / "tests" / "data" / "public"]
    files = [p for r in roots for p in ([r] if r.is_file() else sorted(r.rglob("*"))) if p.is_file()]
    differences, outside, seen = defaultdict(list), [], set()
    scans = 0
    for path in files:
        if path.read_bytes() in seen:
            continue
        seen.add(path.read_bytes())
        second = {s.number: (s, r) for s, r in calculate(path) if r}
        for scan in read_file(path).scans if second else ():
            if scan.index not in second:
                continue
            raw, theirs = second[scan.index]
            if raw.curve != "pdd" and not raw.electron and not raw.wedged and scan.meta.fff is None:
                scan = scan.with_beam("fff" if raw.fff else "flattened")  # what only the name of the file says
            try:
                ours = analyze(scan)
            except ValueError:
                continue
            scans += 1
            step = float(np.median(np.diff(np.unique(raw.points[:, 0]))))
            beam = ours.beam + (" depth dose" if raw.curve == "pdd" else " profile")
            far = []
            for key, value in theirs.items():
                here = ours.get(key)
                if value is None and here is None:
                    continue
                gap = math.inf if value is None or here is None else abs(here - value)
                differences[beam, key].append(gap)
                if gap > LIMITS.get(key, LIMIT):
                    far.append(f"{key} {here} / {value}" if math.isinf(gap) else f"{key} {here:.2f} / {value:.2f}")
            if far:
                note = "coarse steps" if step > COARSE_MM or any("steps (> 1 mm)" in w for w in ours.warnings) else "CHECK"
                outside.append((note, len(far), f"{path.name} #{scan.index}: {', '.join(far)}"))
    print(f"{scans} scans, {sum(map(len, differences.values()))} values. Differences without sign, mm or %:\n")
    print(f"{'beam':24s}{'quantity':16s}{'n':>6s}{'median':>10s}{'95 %':>10s}{'largest':>10s}")
    for (beam, key), gaps in sorted(differences.items()):
        print(f"{beam:24s}{key:16s}{len(gaps):6d}{np.median(gaps):10.4f}{np.percentile(gaps, 95):10.4f}{max(gaps):10.4f}")
    print(f"\nOutside the limits: {sum(n for _, n, _ in outside)} values in {len(outside)} scans (gamma_analyzer / second)")
    for note, _, text in sorted(outside):
        print(f"  [{note}] {text}")
    return 0 if scans else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
