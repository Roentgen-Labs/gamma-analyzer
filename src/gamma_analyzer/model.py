"""Data model: one measured curve (a beam profile or a depth-dose curve) with its set-up metadata.

Positions are always in millimetres: the off-axis distance for profiles (0 = central axis, CAX) and the depth
below the water surface for depth-dose curves. Signals are in the units of the file (relative values only).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum

import numpy as np

OFFAXIS_MM = 1.0  # smaller offsets of a scan line or of the field centre are set-up noise, not a choice


class Curve(str, Enum):
    """Kind of curve."""

    PDD = "pdd"
    INPLANE = "inplane"  # gun-target (GT) axis
    CROSSPLANE = "crossplane"  # left-right (AB) axis
    DIAGONAL = "diagonal"
    PROFILE = "profile"  # a profile whose axis is not known

    @property
    def is_profile(self) -> bool:
        return self is not Curve.PDD

    @property
    def label(self) -> str:
        return {
            Curve.PDD: "depth dose",
            Curve.INPLANE: "in-plane profile",
            Curve.CROSSPLANE: "cross-plane profile",
            Curve.DIAGONAL: "diagonal profile",
            Curve.PROFILE: "profile",
        }[self]


class Modality(str, Enum):
    PHOTON = "photon"
    ELECTRON = "electron"


BEAM_WORDS = {"fff": "an FFF beam", "flattened": "a flattened beam", "electron": "an electron beam",
              "wedged": "a wedged field", "photon": "a photon beam"}


def forced_beam(stated: str, used: str) -> str:
    """The warning for a scan that is analysed as another beam type than its file states."""
    return f"the file states {BEAM_WORDS[stated]}, but the scan was analysed as {BEAM_WORDS[used]}: check the beam type"


@dataclass
class ScanMeta:
    """Set-up of one scan. ``None`` means "not stated in the file"."""

    machine: str | None = None
    modality: Modality | None = None
    energy: float | None = None  # MV for photons, MeV for electrons
    fff: bool | None = None  # True: flattening-filter-free (un-flat) beam
    field_inplane_mm: float | None = None  # collimator setting at the isocentre plane
    field_crossplane_mm: float | None = None
    depth_mm: float | None = None  # profile depth
    ssd_mm: float | None = None
    sad_mm: float | None = None  # source-isocentre distance
    wedge_angle: float | None = None
    detector: str | None = None  # detector name, e.g. "PTW Semiflex 3D"
    detector_type: str | None = None  # e.g. THIMBLE_CHAMBER, ION_CHAMBER, DIODE, SEMICONDUCTOR
    epom: str | None = None  # effective point of measurement handling, as stated in the file
    processing: str | None = None  # processing that changes the curve, e.g. "SMOOTHED_CORR" (not plain factors)
    measured: datetime | None = None
    ionisation: bool = False  # True: an electron depth-ionisation curve (I50 -> R50 conversion applies)
    gantry_deg: float | None = None
    collimator_deg: float | None = None
    offaxis_inplane_mm: float = 0.0  # distance of the scan line from the beam axis
    offaxis_crossplane_mm: float = 0.0
    collimator_offset_inplane_mm: float = 0.0  # centre of an asymmetric field
    collimator_offset_crossplane_mm: float = 0.0
    scan_angle_deg: float | None = None  # oblique scans: angle from the cross-plane axis towards +in-plane
    diagonal: str | None = None  # name of the diagonal in PTW files: FIRST_DIAGONAL or SECOND_DIAGONAL
    inplane_axis: str | None = None  # where positive in-plane positions point: TARGET_GUN (IEC 61217) or GUN_TARGET
    crossplane_axis: str | None = None  # LEFT_RIGHT (IEC 61217) or RIGHT_LEFT
    raw: dict[str, str] = field(default_factory=dict)  # the keys of the file, unchanged


@dataclass
class Scan:
    """One curve as read from a file."""

    curve: Curve
    positions: np.ndarray  # mm
    values: np.ndarray  # signal, file units
    meta: ScanMeta
    reference_signal: np.ndarray | None = None  # reference (monitor) chamber, if the file has it
    source: str = ""  # file name
    index: int = 1  # 1-based number of the scan in its file
    warnings: list[str] = field(default_factory=list)  # found while reading

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=float)
        self.values = np.asarray(self.values, dtype=float)
        if self.reference_signal is not None:
            self.reference_signal = np.asarray(self.reference_signal, dtype=float)
        if self.positions.shape != self.values.shape or self.positions.ndim != 1:
            raise ValueError("positions and values must be 1-D arrays of the same length")

    # -- set-up helpers -------------------------------------------------------------------------------------
    @property
    def nominal_field_mm(self) -> float | None:
        """Collimator setting along the scan axis (None if unknown)."""
        m = self.meta
        if self.curve is Curve.INPLANE:
            return m.field_inplane_mm
        if self.curve is Curve.CROSSPLANE:
            return m.field_crossplane_mm
        if self.curve is Curve.DIAGONAL:
            if m.field_inplane_mm is None or m.field_crossplane_mm is None:
                return None
            if m.scan_angle_deg is None:  # corner to corner
                return float(np.hypot(m.field_inplane_mm, m.field_crossplane_mm))
            c, s = abs(np.cos(np.radians(m.scan_angle_deg))), abs(np.sin(np.radians(m.scan_angle_deg)))
            return float(min(m.field_crossplane_mm / max(c, 1e-9), m.field_inplane_mm / max(s, 1e-9)))
        # PDD or unknown axis: square fields only
        if m.field_inplane_mm is not None and m.field_inplane_mm == m.field_crossplane_mm:
            return m.field_inplane_mm
        if m.field_crossplane_mm is None:
            return m.field_inplane_mm
        if m.field_inplane_mm is None:
            return m.field_crossplane_mm
        return None

    @property
    def magnification(self) -> float | None:
        """(SSD + depth) / SAD: projects the collimator setting onto the measurement plane of a profile."""
        m = self.meta
        if m.ssd_mm is None or m.depth_mm is None:
            return None
        sad = m.sad_mm or 1000.0
        return (m.ssd_mm + m.depth_mm) / sad

    @property
    def projected_field_mm(self) -> float | None:
        """Nominal field width projected to the plane of the profile (None if the geometry is unknown)."""
        f, mag = self.nominal_field_mm, self.magnification
        if f is None or mag is None:
            return None
        return f * mag

    @property
    def is_square(self) -> bool:
        m = self.meta
        return m.field_inplane_mm is not None and m.field_inplane_mm == m.field_crossplane_mm

    @property
    def stated_beam(self) -> str | None:
        """The beam type the file states: electron, wedged, fff, flattened, photon (FFF or not is not said) or None."""
        m = self.meta
        if m.modality is Modality.ELECTRON:
            return "electron"
        if m.wedge_angle:
            return "wedged"
        if m.fff is not None:
            return "fff" if m.fff else "flattened"
        return "photon" if m.modality is Modality.PHOTON else None

    def with_beam(self, beam: str) -> Scan:
        """The scan with the beam type (fff, flattened or electron) filled in; the scan itself if its file states one."""
        if beam not in ("fff", "flattened", "electron"):
            raise ValueError("beam must be 'fff', 'flattened' or 'electron'")
        if beam == "electron":
            return self.with_meta(modality=Modality.ELECTRON) if self.stated_beam is None else self
        if self.stated_beam not in (None, "photon"):
            return self
        return self.with_meta(modality=Modality.PHOTON, fff=beam == "fff")

    @property
    def axis_direction(self) -> str | None:
        """Where the positive positions of a principal-axis profile point (None: not stated in the file)."""
        return {Curve.INPLANE: self.meta.inplane_axis, Curve.CROSSPLANE: self.meta.crossplane_axis}.get(self.curve)

    def mirrored(self, relabel: bool = True) -> Scan:
        """The same profile with its position axis reversed (left and right exchanged).

        ``relabel=False`` keeps the stated axis direction: for a file whose statement is wrong.
        """
        if not self.curve.is_profile:
            raise ValueError("a depth-dose curve has no left and right")
        flip = {"TARGET_GUN": "GUN_TARGET", "GUN_TARGET": "TARGET_GUN", "LEFT_RIGHT": "RIGHT_LEFT",
                "RIGHT_LEFT": "LEFT_RIGHT"}
        m = self.meta
        changes: dict = {}
        if self.curve is Curve.INPLANE:
            changes = {"inplane_axis": flip.get(m.inplane_axis or "") if relabel else m.inplane_axis,
                       "collimator_offset_inplane_mm": -m.collimator_offset_inplane_mm or 0.0}
        elif self.curve is Curve.CROSSPLANE:
            changes = {"crossplane_axis": flip.get(m.crossplane_axis or "") if relabel else m.crossplane_axis,
                       "collimator_offset_crossplane_mm": -m.collimator_offset_crossplane_mm or 0.0}
        elif m.scan_angle_deg is not None and relabel:
            changes = {"scan_angle_deg": m.scan_angle_deg + (180.0 if m.scan_angle_deg <= 0 else -180.0)}
        reference = None if self.reference_signal is None else self.reference_signal[::-1]
        return replace(self, positions=-self.positions[::-1], values=self.values[::-1], reference_signal=reference,
                       meta=replace(m, **changes), warnings=list(self.warnings))

    @property
    def label(self) -> str:
        return f"{self.source}#{self.index}" if self.source else f"scan {self.index}"

    def describe(self) -> str:
        """Short human description, e.g. ``6 MV FFF in-plane profile, 200x200 mm, depth 100 mm, SSD 900 mm``."""
        m = self.meta
        parts: list[str] = []
        if m.energy is not None:
            unit = "MeV" if m.modality is Modality.ELECTRON else "MV"
            parts.append(f"{m.energy:g} {unit}")
        elif m.modality is not None:
            parts.append(m.modality.value)
        if m.fff:
            parts.append("FFF")
        head = " ".join(parts)
        text = f"{head} {self.curve.label}".strip()
        details: list[str] = []
        if m.field_inplane_mm is not None or m.field_crossplane_mm is not None:
            fi = "?" if m.field_inplane_mm is None else f"{m.field_inplane_mm:g}"
            fc = "?" if m.field_crossplane_mm is None else f"{m.field_crossplane_mm:g}"
            details.append(f"{fc}x{fi} mm" if fi != fc else f"{fi}x{fi} mm")
        if self.curve.is_profile and m.depth_mm is not None:
            details.append(f"depth {m.depth_mm:g} mm")
        if m.ssd_mm is not None:
            details.append(f"SSD {m.ssd_mm:g} mm")
        if m.wedge_angle:
            details.append(f"wedge {m.wedge_angle:g} deg")
        if self.curve is Curve.DIAGONAL:
            if m.diagonal:
                details.append(m.diagonal.replace("_", " ").lower())
            elif m.scan_angle_deg is not None:
                details.append(f"at {m.scan_angle_deg:.0f} deg")
        details += [f"{name} {inplane:g}/{cross:g} mm (in-/cross-plane)" for name, inplane, cross in (
            ("off axis", m.offaxis_inplane_mm, m.offaxis_crossplane_mm),
            ("field centre", m.collimator_offset_inplane_mm, m.collimator_offset_crossplane_mm))
            if max(abs(inplane), abs(cross)) >= OFFAXIS_MM]
        return text + (", " + ", ".join(details) if details else "")

    def with_meta(self, **changes) -> Scan:
        """Copy with metadata fields replaced (e.g. ``fff=True`` when the file does not say)."""
        return replace(self, meta=replace(self.meta, **changes), warnings=list(self.warnings))

    def with_curve(self, curve: Curve) -> Scan:
        return replace(self, curve=curve, warnings=list(self.warnings))


@dataclass
class FileRead:
    """Everything read from one file."""

    format: str
    scans: list[Scan]
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, str] = field(default_factory=dict)  # file-level keys
