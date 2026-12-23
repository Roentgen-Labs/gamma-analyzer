"""Parts shared by the readers: numbers, dates, and the scan line behind a list of in-plane/cross-plane/depth points."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from ..model import OFFAXIS_MM, Curve

NUMBER = re.compile(r"[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][-+]?\d+)?")
STILL_MM = 2.0  # a coordinate that changes less than this, or by less than STILL_FRACTION of the scan length,
STILL_FRACTION = 0.02  # was not scanned: tank tilt, positioning noise
DEPTH_DRIFT_WARN_MM = 1.0


def number(text: str | None) -> float | None:
    """The number in ``text``, which must hold nothing else; accepts a decimal comma."""
    if text is None or not NUMBER.fullmatch(text.strip()):
        return None
    return float(text.strip().replace(",", "."))


def numbers(text: str) -> list[float]:
    """Every number in ``text`` in order, whatever stands between them (units, 'x', tabs); accepts decimal commas."""
    return [float(tok.replace(",", ".")) for tok in NUMBER.findall(text)]


def day_month_year(text: str) -> tuple[datetime | None, str | None]:
    """A numeric date with an unknown order of day and month: (date, problem).

    ``22/05/2021`` can only be 22 May; ``06/12/2012`` is 6 December or 12 June depending on the computer that wrote
    it, so no date is returned for it.
    """
    m = re.match(r"\s*(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([ap])?)?", text, re.I)
    if m is None:
        return None, f"date '{text.strip()[:30]}' not understood"
    a, b, year = int(m[1]), int(m[2]), int(m[3])
    if len(m[3]) == 2:
        return None, f"date '{m[0].strip()}' has a two-digit year: not used"
    if a <= 12 and b <= 12 and a != b:
        return None, f"date '{m[0].strip()}' could be day/month or month/day: not used"
    day, month = (a, b) if a > 12 or a == b else (b, a)
    hour, minute, second = int(m[4] or 0), int(m[5] or 0), int(m[6] or 0)
    if m[7]:
        hour = hour % 12 + (12 if m[7].lower() == "p" else 0)
    try:
        return datetime(year, month, day, hour, minute, second), None
    except ValueError:
        return None, f"date '{m[0].strip()}' not understood"


class NotAScanLine(ValueError):
    """The points do not form a depth-dose curve or a profile at one depth."""


@dataclass
class ScanLine:
    curve: Curve
    positions: np.ndarray  # mm; depth for depth-dose curves, otherwise distance from the beam axis along the line
    depth_mm: float | None = None  # profiles
    offaxis_inplane_mm: float = 0.0
    offaxis_crossplane_mm: float = 0.0
    angle_deg: float | None = None  # oblique lines
    warnings: list[str] = field(default_factory=list)

    @property
    def off_axis(self) -> bool:
        return max(abs(self.offaxis_inplane_mm), abs(self.offaxis_crossplane_mm)) >= OFFAXIS_MM

    def meta(self) -> dict:
        """The ScanMeta fields that follow from the scan line."""
        return {"depth_mm": self.depth_mm, "offaxis_inplane_mm": self.offaxis_inplane_mm,
                "offaxis_crossplane_mm": self.offaxis_crossplane_mm, "scan_angle_deg": self.angle_deg}


def scan_line(inplane, crossplane, depth) -> ScanLine:
    """Find out from the three coordinates (mm) of every sample which line was scanned.

    The coordinate that moves decides, not the name of the scan in the file: only depth -> depth dose; only one
    lateral coordinate -> in-plane or cross-plane profile; both -> oblique profile, with positions measured along
    the line and positive towards positive cross-plane positions. Lines that change depth and lateral position
    together (fan lines, free scans) are refused, because neither analysis applies to them.
    """
    y, x, z = (np.asarray(v, dtype=float) for v in (inplane, crossplane, depth))
    span = {"y": float(np.ptp(y)), "x": float(np.ptp(x)), "z": float(np.ptp(z))}
    longest = max(span.values())
    if longest <= 0:
        raise NotAScanLine("all points have the same position")
    limit = min(max(STILL_MM, STILL_FRACTION * longest), longest / 2)
    moving = {k for k, v in span.items() if v > limit}
    warnings: list[str] = []
    if "z" in moving and len(moving) > 1:
        raise NotAScanLine("depth and lateral position change together (fan line or free scan): only depth-dose curves "
                           "along the beam and profiles at one depth can be analysed")
    if moving == {"z"}:
        if -z.min() > z.max():
            z = -z
            warnings.append("depths were negative in the file; their sign was reversed")
        line = ScanLine(Curve.PDD, z, None, float(np.median(y)), float(np.median(x)), warnings=warnings)
    else:
        drift = span["z"]
        if drift > DEPTH_DRIFT_WARN_MM:
            warnings.append(f"the depth changes by {drift:.1f} mm during the profile")
        level = float(np.median(np.abs(z)))
        if moving == {"y"}:
            line = ScanLine(Curve.INPLANE, y, level, 0.0, float(np.median(x)), warnings=warnings)
        elif moving == {"x"}:
            line = ScanLine(Curve.CROSSPLANE, x, level, float(np.median(y)), 0.0, warnings=warnings)
        else:
            line = _oblique(y, x, level, warnings)
    if line.off_axis:
        what = "depth dose measured" if line.curve is Curve.PDD else "profile scanned"
        warnings.append(f"{what} off axis (in-plane {line.offaxis_inplane_mm:g} mm, cross-plane "
                        f"{line.offaxis_crossplane_mm:g} mm)")
    return line


def _oblique(y: np.ndarray, x: np.ndarray, level: float, warnings: list[str]) -> ScanLine:
    i, k = int(np.argmin(x)), int(np.argmax(x))  # positive direction: towards +cross-plane
    dx, dy = x[k] - x[i], y[k] - y[i]
    norm = float(np.hypot(dx, dy))
    dx, dy = dx / norm, dy / norm
    offset = -x * dy + y * dx  # signed distance from the parallel line through the beam axis
    if float(np.ptp(offset)) > max(STILL_MM, STILL_FRACTION * float(np.hypot(np.ptp(x), np.ptp(y)))):
        raise NotAScanLine("the points do not lie on a straight line")
    off = float(np.median(offset))
    return ScanLine(Curve.DIAGONAL, x * dx + y * dy, level, off * dx, -off * dy, float(np.degrees(np.arctan2(dy, dx))),
                    warnings)
