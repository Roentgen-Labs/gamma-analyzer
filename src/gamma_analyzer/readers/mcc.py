"""PTW CC-Export files (``.mcc``) from BeamScan, MEPHYSTO mc2 and the array programs (MultiCheck, BeamAdjust, VeriSoft).

Layout (confirmed on BeamScan, MP3, OCTAVIUS and STARCHECK exports, ``FORMAT=CC-Export V1.9``)::

    BEGIN_SCAN_DATA
        FORMAT=CC-Export V1.9
        BEGIN_SCAN  1
            KEY=value            (set-up metadata)
            BEGIN_DATA
                position  signal  [reference signal | #chamber number]
            END_DATA
        END_SCAN  1
        ...
    END_SCAN_DATA

Positions are in mm. The second column is the field-detector signal; the optional third column is the reference
(monitor) chamber, which is kept for the beam-stability check and is *not* divided into the signal. Array files have
``#n``, the number of the chamber, in its place.

``INPLANE_AXIS_DIR`` and ``CROSSPLANE_AXIS_DIR`` say where positive positions point (IEC 61217: TARGET_GUN and
LEFT_RIGHT). Positions are kept as they are in the file; the direction is stored with the scan, and a comparison of
two scans with opposite directions mirrors one of them.
"""

from __future__ import annotations

from datetime import datetime

from ..model import OFFAXIS_MM, Curve, FileRead, Modality, Scan, ScanMeta

INPLANE_AXES = ("TARGET_GUN", "GUN_TARGET")
CROSSPLANE_AXES = ("LEFT_RIGHT", "RIGHT_LEFT")
PLAIN_FACTORS = ("AIR_DENSITY_CORR", "CROSSCALIB_CORR")  # one factor for the whole scan: the shape is unchanged

_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}


def parse_date(text: str) -> datetime | None:
    """``09-Apr-2026 10:31:31`` (locale-independent)."""
    try:
        date_part, _, time_part = text.strip().partition(" ")
        day, mon, year = date_part.split("-")
        h, mi, s = (time_part or "00:00:00").split(":")
        return datetime(int(year), _MONTHS[mon[:3].upper()], int(day), int(h), int(mi), int(float(s)))
    except (ValueError, KeyError):
        return None


def _float(meta: dict[str, str], key: str) -> float | None:
    value = meta.get(key)
    if value is None or not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _diagonal(meta: dict[str, str]) -> str | None:
    value = meta.get("SCAN_DIAGONAL", "").strip().upper()
    return None if value in ("", "NOT_DIAGONAL") else value


def _oblique_angle(meta: dict[str, str]) -> float | None:
    """Angle of an oblique scan from the cross-plane axis; None for scans along an axis.

    ``SCAN_ANGLE`` is counted from the axis named by the curve type. Some programs write 90 for every in-plane scan,
    so multiples of 90 say nothing.
    """
    angle = _float(meta, "SCAN_ANGLE")
    if angle is None or abs(angle - 90.0 * round(angle / 90.0)) < 0.5:
        return None
    return angle + (90.0 if meta.get("SCAN_CURVETYPE", "").strip().upper().startswith("INPLANE") else 0.0)


def _curve(meta: dict[str, str]) -> tuple[Curve | None, str | None]:
    kind = meta.get("SCAN_CURVETYPE", "").strip().upper()
    if kind == "PDD":
        return Curve.PDD, None
    if "PROFILE" in kind:
        if "DIAGONAL" in kind or _diagonal(meta) or _oblique_angle(meta) is not None:
            return Curve.DIAGONAL, None
        if kind.startswith("INPLANE"):
            return Curve.INPLANE, None
        if kind.startswith("CROSSPLANE"):
            return Curve.CROSSPLANE, None
        return Curve.PROFILE, f"profile type {kind} not recognised; treated as a profile of unknown axis"
    return None, f"curve type '{kind or '(missing)'}' is not supported (profiles and PDDs only)"


def _fff(meta: dict[str, str]) -> tuple[bool | None, str | None]:
    if "FILTER" not in meta:
        return None, None
    value = meta["FILTER"].strip().upper()
    if "FFF" in value or "UNFLAT" in value or "FLATTENING_FILTER_FREE" in value:
        return True, None
    if value in ("FF", "WFF", "FLAT", "FLATTENED", "STANDARD", "STD"):  # WFF: with flattening filter
        return False, None
    return None, f"FILTER={meta['FILTER'].strip()} not recognised: state whether the beam is FFF"


def _modality(meta: dict[str, str]) -> tuple[Modality | None, str | None]:
    value = meta.get("MODALITY", "").strip().upper()
    if value in ("X", "PHOTON", "PHOTONS", "CO", "CO60", "CO-60"):
        return Modality.PHOTON, None
    if value in ("E", "EL", "ELE", "ELECTRON", "ELECTRONS"):
        return Modality.ELECTRON, None
    if not value:
        return None, None
    return None, f"MODALITY={meta['MODALITY'].strip()} not recognised: state whether these are photons or electrons"


def _wedge(meta: dict[str, str], modality: Modality | None) -> tuple[float | None, str | None]:
    angle, name = _float(meta, "WEDGE_ANGLE"), meta.get("WEDGE", "").strip()
    if angle is not None or name.upper() in ("", "NONE", "NO", "OPEN") or modality is Modality.ELECTRON:  # the applicator
        return angle, None
    return None, f"wedge '{name}' in the file without its angle: enter the wedge angle"


def _array_device(meta: dict[str, str]) -> bool:
    return meta.get("SCAN_DEVICE", "").strip().upper().startswith(("OCTAVIUS", "STARCHECK", "2D_ARRAY", "2D-ARRAY"))


def _scan_from_block(meta: dict[str, str], rows: list[list[float]], number: int, source: str) -> tuple[Scan | None, list[str]]:
    warnings: list[str] = []
    curve, problem = _curve(meta)
    if curve is None:
        return None, [f"scan {number}: {problem}; skipped"]
    if problem:
        warnings.append(problem)
    if not rows:
        return None, [f"scan {number}: no data; skipped"]
    width = min(len(r) for r in rows)
    if width < 2:
        return None, [f"scan {number}: data lines have fewer than 2 columns; skipped"]
    positions = [r[0] for r in rows]
    values = [r[1] for r in rows]
    reference = [r[2] for r in rows] if width >= 3 else None

    modality, modality_problem = _modality(meta)
    fff, fff_problem = _fff(meta)
    wedge, wedge_problem = _wedge(meta, modality)
    warnings += [w for w in (modality_problem, fff_problem, wedge_problem) if w]
    if modality is Modality.ELECTRON:
        fff = None
    epom = None
    if "EPOM_MODE" in meta or "EPOM_DEPTH_SHIFT" in meta:
        epom = f"{meta.get('EPOM_MODE', '?').strip()} (EPOM_DEPTH_SHIFT={meta.get('EPOM_DEPTH_SHIFT', '?').strip()})"
    detector_type = meta.get("DETECTOR", "").strip() or None
    sub = meta.get("DETECTOR_SUBCODE", "").strip()
    corrections = [c.strip() for c in meta.get("CORRECTIONS", "").split(";") if c.strip()]
    processing = ";".join(c for c in corrections if c.upper() not in PLAIN_FACTORS) or None
    if processing:
        warnings.append(f"processed by the scanner software before export (CORRECTIONS={processing}); "
                        "baseline and measurement should be processed alike")
    depth = _float(meta, "SCAN_DEPTH") if curve.is_profile else None
    if depth == 0.0 and _array_device(meta):
        depth = None
        warnings.append("array measurement: the file does not state the depth (SCAN_DEPTH=0)")
    directions = {key: meta.get(key, "").strip().upper() for key in ("INPLANE_AXIS_DIR", "CROSSPLANE_AXIS_DIR")}
    smeta = ScanMeta(
        machine=meta.get("LINAC", "").strip() or None,
        modality=modality,
        energy=_float(meta, "ENERGY"),
        fff=fff,
        field_inplane_mm=_float(meta, "FIELD_INPLANE"),
        field_crossplane_mm=_float(meta, "FIELD_CROSSPLANE"),
        depth_mm=depth,
        ssd_mm=_float(meta, "SSD"),
        sad_mm=_float(meta, "ISOCENTER"),
        wedge_angle=wedge,
        detector=meta.get("DETECTOR_NAME", "").strip() or None,
        detector_type=(f"{detector_type}/{sub}" if detector_type and sub else detector_type),
        epom=epom,
        processing=processing,
        measured=parse_date(meta["MEAS_DATE"]) if "MEAS_DATE" in meta else None,
        gantry_deg=_float(meta, "GANTRY"),
        collimator_deg=_float(meta, "COLL_ANGLE"),
        offaxis_inplane_mm=_float(meta, "SCAN_OFFAXIS_INPLANE") or 0.0,
        offaxis_crossplane_mm=_float(meta, "SCAN_OFFAXIS_CROSSPLANE") or 0.0,
        collimator_offset_inplane_mm=_float(meta, "COLL_OFFSET_INPLANE") or 0.0,
        collimator_offset_crossplane_mm=_float(meta, "COLL_OFFSET_CROSSPLANE") or 0.0,
        scan_angle_deg=_oblique_angle(meta) if curve is Curve.DIAGONAL else None,
        diagonal=_diagonal(meta) if curve is Curve.DIAGONAL else None,
        inplane_axis=directions["INPLANE_AXIS_DIR"] if directions["INPLANE_AXIS_DIR"] in INPLANE_AXES else None,
        crossplane_axis=(directions["CROSSPLANE_AXIS_DIR"] if directions["CROSSPLANE_AXIS_DIR"] in CROSSPLANE_AXES
                         else None),
        raw=dict(meta),
    )
    if curve.is_profile and max(abs(smeta.offaxis_inplane_mm), abs(smeta.offaxis_crossplane_mm)) >= OFFAXIS_MM:
        warnings.append(f"profile scanned off axis (in-plane {smeta.offaxis_inplane_mm:g} mm, "
                        f"cross-plane {smeta.offaxis_crossplane_mm:g} mm)")
    if smeta.scan_angle_deg is not None:
        warnings.append(f"oblique scan (SCAN_ANGLE={meta['SCAN_ANGLE'].strip()} deg): analysed as a diagonal profile")
    if smeta.wedge_angle:
        warnings.append(f"wedged field ({smeta.wedge_angle:g} deg): gamma only, no flatness/symmetry")
    scan = Scan(curve=curve, positions=positions, values=values, meta=smeta, reference_signal=reference,
                source=source, index=number, warnings=warnings)
    return scan, []


def parse_mcc(text: str, source: str = "") -> FileRead:
    """Parse the text of a CC-Export file."""
    file_meta: dict[str, str] = {}
    scans: list[Scan] = []
    warnings: list[str] = []
    meta: dict[str, str] | None = None
    rows: list[list[float]] = []
    in_data = False
    number = 0
    seen_start = False

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line == "BEGIN_SCAN_DATA":
            seen_start = True
            continue
        if line == "END_SCAN_DATA":
            break
        if line.startswith("BEGIN_SCAN") and not line.startswith("BEGIN_SCAN_DATA"):
            parts = line.split()
            try:
                number = int(parts[1]) if len(parts) > 1 else len(scans) + 1
            except ValueError:
                number = len(scans) + 1
            meta, rows, in_data = {}, [], False
            continue
        if line.startswith("END_SCAN"):
            if meta is not None:
                scan, problems = _scan_from_block(meta, rows, number, source)
                warnings.extend(problems)
                if scan is not None:
                    scans.append(scan)
            meta, rows, in_data = None, [], False
            continue
        if line == "BEGIN_DATA":
            in_data = True
            continue
        if line == "END_DATA":
            in_data = False
            continue
        if in_data:
            try:
                rows.append([float(tok) for tok in line.replace(";", " ").split() if not tok.startswith("#")])
            except ValueError:
                warnings.append(f"line {lineno}: data line not understood, ignored: {line[:60]}")
            continue
        key, sep, value = line.partition("=")
        if sep:
            (meta if meta is not None else file_meta)[key.strip()] = value.strip()

    if not seen_start:
        raise ValueError("not a CC-Export (.mcc) file: BEGIN_SCAN_DATA not found")
    return FileRead(format="PTW CC-Export (mcc)", scans=scans, warnings=warnings, meta=file_meta)
