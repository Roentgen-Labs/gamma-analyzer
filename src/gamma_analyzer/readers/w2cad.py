"""w2CAD text (``$STOM ... $ENOM`` blocks), the exchange format of water-tank programs and Eclipse beam data::

    $NUMS 002
    $STOM
    # Detector: CC 13 Field   (comment)
    %VERSION 02
    %DATE 14-10-2011          (day-month-year)
    %DETY CHA                 (CHA chamber, DIO diode)
    %BMTY PHO                 (PHO / ELE)
    %ENERGY 006.00            (often missing)
    %FLSZ 400*150             (mm)
    %TYPE WLP                 (OPD open depth dose, OPP open profile, DPR diagonal, WDD / WDP / WLP wedged)
    %WDGL 60                  (wedge angle)
    %AXIS Y                   (axis that moves: X, Y, Z, or D for a diagonal)
    %PNTS 829
    %SSD  1000
    %DPTH 015                 (profile depth, mm)
    <+000.0 -252.7 +015.0 +007.2>     (X, Y, Z in mm; dose)
    $ENOM
    $ENOF

There is no public specification. The layout above holds for every public example found, from eight sources; X =
cross-plane, Y = in-plane and the in-plane size first in ``%FLSZ`` follow from Varian's representative beam data, whose
w2CAD files were checked against the values in Varian's own Excel tables (docs/VALIDATION.md).
"""

from __future__ import annotations

import re
from datetime import datetime

import numpy as np

from ..model import Curve, FileRead, Modality, Scan, ScanMeta
from .common import NotAScanLine, number, scan_line

_POINT = re.compile(r"<([^>]*)>")
_AXES = {"X": Curve.CROSSPLANE, "Y": Curve.INPLANE, "Z": Curve.PDD, "D": Curve.DIAGONAL}
_DEPTH_DOSE = re.compile(r"OPD|WDD|.*DEPTHDOSE", re.IGNORECASE)  # %TYPE


def _date(text: str) -> datetime | None:
    try:
        return datetime.strptime(text.strip(), "%d-%m-%Y")
    except ValueError:
        return None


def _block(meta: dict[str, str], comments: list[str], points: list[list[float]], index: int,
           source: str) -> tuple[Scan | None, list[str]]:
    if not points or min(len(p) for p in points) < 4:
        return None, [f"w2CAD block {index}: needs points with X, Y, Z and dose; skipped"]
    xs, ys, zs, dose = np.asarray([p[:4] for p in points], dtype=float).T
    # Eclipse writes the depths of its open-beam depth doses into the first column
    depth_first = bool(_DEPTH_DOSE.match(meta.get("TYPE", ""))) and not zs.any() and not ys.any() and xs.min() >= 0
    if depth_first:
        xs, zs = zs, xs
    try:
        line = scan_line(inplane=ys, crossplane=xs, depth=zs)
    except NotAScanLine as e:
        return None, [f"w2CAD block {index}: {e}; skipped"]
    warnings = list(line.warnings)
    if depth_first:
        warnings.append(f"%TYPE {meta['TYPE']} with positions in the first column only: read as a depth dose")
    stated = _AXES.get(meta.get("AXIS", "").strip().upper()[:1])
    if stated is not None and stated is not line.curve:
        warnings.append(f"%AXIS {meta['AXIS']} does not agree with the points, which are those of a {line.curve.label}")
    dpth = number(meta.get("DPTH"))
    if line.curve.is_profile and dpth is not None and line.depth_mm is not None and abs(dpth - line.depth_mm) > 1.0:
        warnings.append(f"%DPTH {dpth:g} mm does not agree with the depth of the points ({line.depth_mm:g} mm, used)")

    said = {}
    for text in comments:
        key, sep, value = text.partition(":")
        if sep and value.strip():
            said[key.strip().lower()] = value.strip()
    sizes = [number(v) for v in re.split(r"[*xX]", meta.get("FLSZ", ""))]
    modality = {"PHO": Modality.PHOTON, "ELE": Modality.ELECTRON}.get(meta.get("BMTY", "").upper()[:3])
    energy = next((number(re.sub(r"[^0-9.,+-]", "", meta[k])) for k in ("ENERGY", "ENER", "BMEN") if k in meta), None)
    fff = None
    if modality is Modality.PHOTON and "FFF" in " ".join([meta.get("ENERGY", ""), said.get("machine", "")]).upper():
        fff = True
    wedge = number(meta.get("WDGL"))
    if wedge or meta.get("TYPE", "").upper().startswith("W"):
        warnings.append("wedged field: gamma only, no flatness/symmetry" + ("" if wedge else "; enter the wedge angle"))
    scan_meta = ScanMeta(
        machine=said.get("machine"),
        modality=modality,
        energy=energy,
        fff=fff,
        field_inplane_mm=sizes[0] if len(sizes) == 2 else None,
        field_crossplane_mm=sizes[1] if len(sizes) == 2 else None,
        ssd_mm=number(meta.get("SSD")),
        wedge_angle=wedge or None,
        detector=said.get("detector"),
        detector_type={"CHA": "ION_CHAMBER", "DIO": "DIODE"}.get(meta.get("DETY", "").upper()[:3]),
        measured=_date(meta.get("DATE", "")),
        raw={f"%{k}": v for k, v in meta.items()},
        **line.meta(),
    )
    npts = number(meta.get("PNTS"))
    if npts is not None and int(npts) != len(points):
        warnings.append(f"%PNTS says {int(npts)} points but {len(points)} were found")
    return Scan(curve=line.curve, positions=line.positions, values=dose, meta=scan_meta, source=source, index=index,
                warnings=warnings), []


def parse_w2cad(text: str, source: str = "") -> FileRead:
    if "$STOM" not in text.upper():
        raise ValueError("not a w2CAD file: $STOM not found")
    scans: list[Scan] = []
    warnings: list[str] = []
    meta: dict[str, str] | None = None
    points: list[list[float]] = []
    comments: list[str] = []
    count = 0
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line, _, comment = (part.strip() for part in raw_line.partition("#"))
        if comment and meta is not None:
            comments.append(comment)
        if not line:
            continue
        upper = line.upper()
        if upper.startswith("$STOM"):
            meta, points, comments = {}, [], []
        elif upper.startswith("$ENOM"):
            if meta is not None:
                count += 1
                scan, problems = _block(meta, comments, points, count, source)
                warnings.extend(problems)
                if scan is not None:
                    scans.append(scan)
            meta = None
        elif upper.startswith("$ENOF"):
            break
        elif meta is not None and line.startswith("%"):
            key, _, value = line[1:].partition(" ")
            meta[key.strip().upper()] = value.strip()
        elif meta is not None and line.startswith("<"):
            match = _POINT.search(line)
            values = [number(tok) for tok in match.group(1).split()] if match else [None]
            if None in values:
                warnings.append(f"line {lineno}: point not understood, ignored")
            else:
                points.append(values)
    return FileRead(format="w2CAD", scans=scans, warnings=warnings)
