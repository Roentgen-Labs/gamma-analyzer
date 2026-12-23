"""AERB tolerances (deviation from baseline) and acceptance limits (absolute values).

Sources:

* AERB, *Quality Assurance/Acceptance Test for Un-flat (FFF) beam* (2012), Table 1.
* AERB QA format *Medical Linear Accelerator* (eLORA spreadsheet): section 6 (FFF, deviation from baseline),
  2.6 (flattened photons, acceptance), 2.7 (electrons, acceptance), 3.2 (IMRT-capable linacs, consistency).

Where AERB gives no constancy value the tolerance is marked "local default" and should be set by the institution.
All values can be replaced through :class:`ToleranceSet`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..model import OFFAXIS_MM, Curve, Scan


@dataclass(frozen=True)
class Tolerance:
    """Allowed deviation of a parameter from its baseline value."""

    key: str
    kind: str  # "mm": |measured - baseline| in mm; "pct": a percentage (decision D1); "rel": relative change in %
    limit: float
    source: str
    fields_mm: tuple[float, ...] = ()  # field sizes for which the source defines it (empty: any)

    def deviation(self, reference: float, measured: float, percent_mode: str = "relative") -> tuple[float, str]:
        """Deviation in the unit the tolerance is expressed in: (value, unit label)."""
        diff = measured - reference
        if self.kind == "mm":
            return diff, "mm"
        if self.kind == "rel" or (self.kind == "pct" and percent_mode == "relative"):
            if reference == 0:
                return float("inf"), "% rel."
            return 100.0 * diff / reference, "% rel."
        return diff, "% pts"

    def passes(self, reference: float, measured: float, percent_mode: str = "relative") -> bool:
        value, _ = self.deviation(reference, measured, percent_mode)
        return abs(value) <= self.limit + 1e-9

    @property
    def text(self) -> str:
        if self.kind == "mm":
            return f"+/-{self.limit:g} mm"
        return f"+/-{self.limit:g} %"


@dataclass(frozen=True)
class Limit:
    """Acceptance limit on the value of a single scan, applied when its condition holds."""

    key: str
    low: float | None
    high: float | None
    source: str
    condition: str  # human-readable condition
    strict_high: bool = False  # "< high" instead of "<= high"

    def check(self, value: float) -> bool:
        if self.low is not None and value < self.low - 1e-9:
            return False
        if self.high is not None:
            if self.strict_high and value >= self.high:
                return False
            if value > self.high + 1e-9:
                return False
        return True

    @property
    def text(self) -> str:
        if self.low is not None and self.high is not None:
            return f"{self.low:g} to {self.high:g}"
        if self.high is not None:
            return f"{'<' if self.strict_high else '<='} {self.high:g}"
        return f">= {self.low:g}"


FFF_PROFILE = (
    Tolerance("ip_separation", "mm", 2.0, "AERB QA format 6.8; FFF guideline Table 1", (200.0,)),
    Tolerance("x90_width", "mm", 2.0, "AERB QA format 6.9", (200.0,)),
    Tolerance("x75_width", "mm", 2.0, "AERB QA format 6.10", (200.0,)),
    Tolerance("x60_width", "mm", 2.0, "AERB QA format 6.11", (200.0,)),
    Tolerance("x90_left", "mm", 2.0, "AERB FFF guideline 2(f)(iii), Table 1", (200.0,)),
    Tolerance("x90_right", "mm", 2.0, "AERB FFF guideline 2(f)(iii), Table 1", (200.0,)),
    Tolerance("x75_left", "mm", 2.0, "AERB FFF guideline 2(f)(iii), Table 1", (200.0,)),
    Tolerance("x75_right", "mm", 2.0, "AERB FFF guideline 2(f)(iii), Table 1", (200.0,)),
    Tolerance("x60_left", "mm", 2.0, "AERB FFF guideline 2(f)(iii), Table 1", (200.0,)),
    Tolerance("x60_right", "mm", 2.0, "AERB FFF guideline 2(f)(iii), Table 1", (200.0,)),
    Tolerance("penumbra_left", "mm", 2.0, "AERB QA format 6.12", (200.0,)),
    Tolerance("penumbra_right", "mm", 2.0, "AERB QA format 6.12", (200.0,)),
    Tolerance("symmetry", "pct", 2.0, "AERB QA format 6.7", (200.0,)),
    Tolerance("oar_minus", "pct", 2.0, "AERB QA format 6.3/6.4", (100.0,)),
    Tolerance("oar_plus", "pct", 2.0, "AERB QA format 6.3/6.4", (100.0,)),
)

FLATTENED_PROFILE = (
    Tolerance("flatness", "pct", 1.0, "AERB QA format 3.2.4 (IMRT-capable linacs)"),
    Tolerance("symmetry", "pct", 1.0, "AERB QA format 3.2.5 (IMRT-capable linacs)"),
    Tolerance("width50", "mm", 2.0, "local default (no AERB constancy value)"),
    Tolerance("penumbra_left", "mm", 2.0, "local default (no AERB constancy value)"),
    Tolerance("penumbra_right", "mm", 2.0, "local default (no AERB constancy value)"),
)

ELECTRON_PROFILE: tuple[Tolerance, ...] = ()  # AERB gives acceptance limits only (see LIMITS)

FFF_DEPTH_DOSE = (
    Tolerance("dmax", "mm", 2.0, "AERB QA format 6.5", (50.0, 100.0, 200.0)),
    Tolerance("pdd100", "pct", 2.0, "AERB QA format 6.6", (50.0, 100.0, 200.0)),
    Tolerance("tpr20_10", "rel", 2.0, "AERB QA format 6.1 (measured TPR20/10; here estimated from the PDD)", (100.0,)),
)

FLATTENED_DEPTH_DOSE = (
    Tolerance("dmax", "mm", 2.0, "AERB QA format 2.6.12 range (+/-0.2 cm), applied to the baseline"),
    Tolerance("pdd100", "pct", 1.0, "AERB QA format 3.2.6 (IMRT-capable linacs)", (100.0,)),
    Tolerance("tpr20_10", "rel", 1.0, "AERB QA format 3.2.7 (IMRT-capable linacs; estimated from the PDD)", (100.0,)),
)

ELECTRON_DEPTH_DOSE = (
    Tolerance("r100", "mm", 2.0, "AERB QA format 2.7.5 (vs manufacturer value), applied to the baseline", (100.0,)),
    Tolerance("r50", "rel", 4.0, "AERB QA format 2.7.9 (energy stability in terms of R50)", (100.0,)),
)


#: names of the analysis kinds and tolerance keys, for tables and reports
KIND_LABELS = {
    "profile:fff": "FFF photon profiles (AERB un-flat beam)",
    "profile:flattened": "flattened photon profiles",
    "profile:fff-small": "FFF profiles below 10x10 (flattened method, AERB 2(c))",
    "profile:electron": "electron profiles",
    "profile:wedged": "wedged profiles",
    "pdd:photon-fff": "FFF photon depth doses",
    "pdd:photon": "flattened photon depth doses",
    "pdd:electron": "electron depth doses",
}
TOLERANCE_LABELS = {
    "ip_separation": "Separation of the inflection points (field size)",
    "x90_width": "X90 lateral width", "x75_width": "X75 lateral width", "x60_width": "X60 lateral width",
    "x90_left": "X90 distance left of CAX", "x90_right": "X90 distance right of CAX",
    "x75_left": "X75 distance left of CAX", "x75_right": "X75 distance right of CAX",
    "x60_left": "X60 distance left of CAX", "x60_right": "X60 distance right of CAX",
    "penumbra_left": "Penumbra left", "penumbra_right": "Penumbra right", "symmetry": "Symmetry",
    "oar_minus": "OAR at -30 mm", "oar_plus": "OAR at +30 mm", "flatness": "Flatness",
    "width50": "Field width at 50 %", "dmax": "Depth of maximum dose (dmax)", "pdd100": "PDD at 10 cm",
    "tpr20_10": "TPR20,10 (estimated from the PDD)", "r100": "R100", "r50": "R50",
}


@dataclass
class ToleranceSet:
    """Tolerances by analysis kind; replace or edit entries to apply local values."""

    by_kind: dict[str, tuple[Tolerance, ...]] = field(default_factory=lambda: {
        "profile:fff": FFF_PROFILE,
        "profile:flattened": FLATTENED_PROFILE,
        "profile:fff-small": FLATTENED_PROFILE,
        "profile:electron": ELECTRON_PROFILE,
        "profile:wedged": (),
        "pdd:photon-fff": FFF_DEPTH_DOSE,
        "pdd:photon": FLATTENED_DEPTH_DOSE,
        "pdd:electron": ELECTRON_DEPTH_DOSE,
    })

    def for_kind(self, kind: str) -> dict[str, Tolerance]:
        return {t.key: t for t in self.by_kind.get(kind, ())}

    def with_override(self, kind: str, key: str, limit: float | None) -> ToleranceSet:
        """Copy with one limit changed (``None`` removes the tolerance)."""
        items = []
        found = False
        for t in self.by_kind.get(kind, ()):
            if t.key == key:
                found = True
                if limit is not None:
                    items.append(replace(t, limit=limit, source=t.source + " [changed locally]"))
            else:
                items.append(t)
        if not found and limit is not None:
            raise KeyError(f"no tolerance '{key}' for {kind}; add a Tolerance to by_kind instead")
        new = dict(self.by_kind)
        new[kind] = tuple(items)
        return ToleranceSet(by_kind=new)

    def changes(self, base: ToleranceSet | None = None) -> list[str]:
        """The tolerances that differ from ``base`` (default: the built-in AERB set), in words for the report."""
        base = base or ToleranceSet()
        out = []
        for kind in dict.fromkeys([*base.by_kind, *self.by_kind]):
            old, new = base.for_kind(kind), self.for_kind(kind)
            for key in dict.fromkeys([*old, *new]):
                a, b = old.get(key), new.get(key)
                if a is not None and b is not None and (a.kind, a.limit) == (b.kind, b.limit):
                    continue
                name = f"{TOLERANCE_LABELS.get(key, key)}, {KIND_LABELS.get(kind, kind)}"
                if b is None:
                    out.append(f"{name}: removed (was {_pm(a)})")
                elif a is None:
                    out.append(f"{name}: {_pm(b)} (added)")
                else:
                    out.append(f"{name}: {_pm(b)} (was {_pm(a)})")
        return out


def _pm(t: Tolerance) -> str:
    return t.text.replace("+/-", "\u00b1")


def analysis_kind(curve_is_profile: bool, beam: str, fff: bool | None) -> str:
    if curve_is_profile:
        return f"profile:{beam}"
    if beam == "electron":
        return "pdd:electron"
    return "pdd:photon-fff" if fff else "pdd:photon"


# -- acceptance limits --------------------------------------------------------------------------------------------
_TYPICAL = {4.0: (10.0, 63.0, 0.626), 6.0: (15.0, 67.5, 0.677), 10.0: (23.0, 73.0, 0.731),
            15.0: (29.0, 77.0, 0.763), 18.0: (32.0, 79.0, 0.775)}  # dmax (mm), PDD10 (%), TPR20,10 (QA format 2.6)


def _near(value: float | None, target: float, tol: float) -> bool:
    return value is not None and abs(value - target) <= tol


def _electron_profile_depth(scan: Scan) -> bool:
    """Is the profile near the depth of maximum dose, where the AERB electron limits hold?

    AERB names dmax and, for the 90-50 % separation, the "IEC standard measurement depth", which is not defined in the documents
    we have. The range is our reading of both (docs/METHODS.md 2.4): dmax is 12-14 mm at 6 MeV, 20-22 mm at 9 MeV, 27-30 mm at
    12 MeV and 20-35 mm above. Edges widen with depth and in air, so the limits say nothing about profiles at other depths.
    """
    energy, depth = scan.meta.energy, scan.meta.depth_mm
    return bool(energy) and depth is not None and min(1.5 * energy, 20.0) <= depth <= min(2.45 * energy, 36.0)


def acceptance_limits(scan: Scan, kind: str, field_mm: float | None) -> list[Limit]:
    """AERB acceptance limits that apply to this scan (its geometry decides); none for scans off the beam axis."""
    m = scan.meta
    out: list[Limit] = []
    if max(abs(m.offaxis_inplane_mm), abs(m.offaxis_crossplane_mm)) >= OFFAXIS_MM:
        return out
    diagonal = scan.curve is Curve.DIAGONAL
    if diagonal and None not in (m.field_inplane_mm, m.field_crossplane_mm):
        field_mm = max(m.field_inplane_mm, m.field_crossplane_mm)  # the limits are given by the side of the field
    isocentric_10 = _near(m.depth_mm, 100.0, 0.5) and m.ssd_mm is not None and _near(
        m.ssd_mm + (m.depth_mm or 0.0), m.sad_mm or 1000.0, 1.0)
    if kind in ("profile:flattened", "profile:fff-small") and isocentric_10 and field_mm is not None:
        if 50.0 - 1.0 <= field_mm <= 300.0 + 1.0:
            out.append(Limit("flatness", None, 106.0, "AERB QA format 2.6.6", "5x5 to 30x30, 10 cm depth, isocentric"))
        elif field_mm > 300.0 + 1.0:
            out.append(Limit("flatness", None, 110.0, "AERB QA format 2.6.6", "> 30x30, 10 cm depth, isocentric",
                             strict_high=True))
        out.append(Limit("symmetry", None, 103.0, "AERB QA format 2.6.7", "10 cm depth, isocentric"))
    if kind == "profile:flattened" and not diagonal and _near(field_mm, 100.0, 1.0) and m.depth_mm is not None and m.depth_mm <= 40.0:
        for key in ("penumbra_left", "penumbra_right"):
            out.append(Limit(key, None, 10.0, "AERB QA format 2.6.8; SC-1", "10x10 at dmax (80-20 %)"))
    if kind == "profile:electron" and not diagonal and _electron_profile_depth(scan):
        if field_mm is not None and field_mm >= 100.0 - 1.0:
            for key in ("sep90_50_left", "sep90_50_right"):
                out.append(Limit(key, None, 10.0, "AERB QA format 2.7.2",
                                 "10x10 and larger, IEC standard measurement depth"))
        out.append(Limit("symmetry", None, 105.0, "AERB QA format 2.7.3", "dmax, SSD set-up"))
        if _near(field_mm, 100.0, 1.0):
            for key in ("penumbra_left", "penumbra_right"):
                out.append(Limit(key, None, 15.0, "AERB QA format 2.7.4", "10x10 applicator at dmax"))
    if kind == "pdd:photon" and m.energy is not None:
        typical = _TYPICAL.get(round(m.energy, 1))
        square10 = _near(m.field_inplane_mm, 100.0, 1.0) and _near(m.field_crossplane_mm, 100.0, 1.0)
        if typical is not None:
            dmax, pdd10, tpr = typical
            if square10 and _near(m.ssd_mm, 1000.0, 1.0):
                out.append(Limit("dmax", dmax - 2.0, dmax + 2.0, "AERB QA format 2.6.12 (typical value +/-0.2 cm)",
                                 f"{m.energy:g} MV, 10x10, SSD 100 cm"))
                out.append(Limit("pdd100", pdd10 - 2.0, pdd10 + 2.0, "AERB QA format 2.6.13 (typical +/-2 %)",
                                 f"{m.energy:g} MV, 10x10, SSD 100 cm"))
                out.append(Limit("tpr20_10", tpr * 0.97, tpr * 1.03, "AERB QA format 2.6.15 (typical +/-3 %)",
                                 f"{m.energy:g} MV (estimated TPR20,10)"))
        if _near(m.field_inplane_mm, 300.0, 1.0) and _near(m.field_crossplane_mm, 300.0, 1.0):
            high = 70.0 if m.energy <= 4.0 + 1e-6 else 60.0 if m.energy <= 6.0 + 1e-6 else 50.0
            out.append(Limit("surface_dose", None, high, "AERB QA format 2.6.14", f"30x30, {m.energy:g} MV"))
    if kind == "pdd:electron" and m.energy is not None and _near(field_mm, 100.0, 1.0):
        high = 4.0 if m.energy <= 6.0 + 1e-6 else 5.0 if m.energy <= 15.0 + 1e-6 else 10.0
        out.append(Limit("dx", None, high, "AERB QA format 2.7.6", f"{m.energy:g} MeV, 10x10 applicator",
                         strict_high=True))
    return out
