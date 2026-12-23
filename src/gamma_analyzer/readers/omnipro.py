"""IBA RFA-300 ASCII export of OmniPro-Accept and myQA Accept ("BDS format").

Implemented from IBA Dosimetry Technical Note 997-103_TN006 (2009), which lists every line type::

    :MSR  <n>  # No. of measurement in file
    :SYS BDS 0 # Beam Data Scanner System
    %VNR 1.0
    %MOD RAT | ABS | ...        %TYP SCN        %SCN DPT | PRO | DIA | MTX
    %FLD ION | SEM              %DAT MM-DD-YYYY %TIM HH:MM:SS
    %FSZ <in-plane> <cross-plane> (mm)  %BMT PHO|ELE|COB <energy>   %SSD <mm>   %PRD <profile depth, 0.1 mm>
    %WEG <wedge>                %PTS <points>
    = <X> <Y> <Z> <Dose>        (mm, mm, mm, percent with one decimal)
    :EOM # End of Measurement   ...   :EOF

The note does not say which way X and Y run. They are read as X = in-plane (gun-target) and Y = cross-plane, with the
in-plane size first in ``%FSZ``: two independent programs, BistroMath (UMC Utrecht) and the w2CAD-to-RFA-300 converter
used for Varian's representative beam data, both write them so. The depth is taken from the Z column, because programs
write ``%PRD`` in different units and with decimal commas. The format stores doses with one decimal (0.1 %
resolution), which limits the precision of low-gradient crossings such as X90.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from ..model import Curve, FileRead, Modality, Scan, ScanMeta
from .common import NotAScanLine, number, scan_line

AXIS_NOTE = "RFA-300 axes read as X = in-plane (gun-target), Y = cross-plane, Z = depth (the format does not state them)"
_TYPES = {"DPT": (Curve.PDD,), "PRO": (Curve.INPLANE, Curve.CROSSPLANE, Curve.DIAGONAL), "DIA": (Curve.DIAGONAL,)}


def _strip_comment(line: str) -> str:
    return line.split("#", 1)[0].rstrip()


def _block_to_scan(codes: dict[str, list[str]], points: list[list[float]], comments: list[str], number_: int,
                   source: str) -> tuple[Scan | None, list[str]]:
    if not points:
        return None, [f"curve {number_}: no data points; skipped"]
    if min(len(p) for p in points) < 4:
        return None, [f"curve {number_}: data points need X, Y, Z and dose; skipped"]
    first = {k: (v or [""])[0] for k, v in codes.items()}
    scan_type = first.get("SCN", "UDF").upper()
    if scan_type not in ("DPT", "PRO", "DIA", "UDF"):
        return None, [f"curve {number_}: scan type {scan_type} not supported; skipped"]
    xs, ys, zs, dose = np.asarray([p[:4] for p in points], dtype=float).T
    try:
        line = scan_line(inplane=xs, crossplane=ys, depth=zs)
    except NotAScanLine as e:
        return None, [f"curve {number_}: {e}; skipped"]
    warnings = list(line.warnings)
    if line.curve not in _TYPES.get(scan_type, (line.curve,)):
        warnings.append(f"the file calls this scan {scan_type}, but its positions are those of a {line.curve.label}")
    if line.curve.is_profile:
        warnings.append(AXIS_NOTE)
        prd = number(first.get("PRD"))
        if prd is not None and line.depth_mm is not None and min(abs(prd / 10 - line.depth_mm),
                                                                 abs(prd - line.depth_mm)) > 1.0:
            warnings.append(f"%PRD {first['PRD']} does not agree with the depth of the points ({line.depth_mm:g} mm, used)")

    bmt = codes.get("BMT") or []
    modality, energy, fff = None, None, None
    if bmt:
        kind = bmt[0].upper()
        modality = {"PHO": Modality.PHOTON, "COB": Modality.PHOTON, "ELE": Modality.ELECTRON}.get(kind)
        energy = number(bmt[1]) if len(bmt) > 1 and kind != "COB" else None
        fff = True if modality is Modality.PHOTON and "FFF" in " ".join(bmt).upper() else None
        if kind == "COB":
            warnings.append("cobalt-60 beam")
    fsz = codes.get("FSZ") or []
    measured = None
    if first.get("DAT"):
        try:
            measured = datetime.strptime(f"{first['DAT']} {first.get('TIM') or '00:00:00'}", "%m-%d-%Y %H:%M:%S")
        except ValueError:
            warnings.append(f"date {first['DAT']} not understood")
    wedge = number(first.get("WEG"))
    if first.get("MEA") in ("4", "5", "6") or wedge:
        warnings.append("wedged field: gamma only, no flatness/symmetry" + ("" if wedge else "; enter the wedge angle"))
    raw = {f"%{k}": " ".join(v) for k, v in codes.items()}
    if comments:
        raw["comments"] = " | ".join(c for c in comments if c)
    meta = ScanMeta(
        modality=modality,
        energy=energy,
        fff=fff,
        field_inplane_mm=number(fsz[0]) if fsz else None,
        field_crossplane_mm=number(fsz[1]) if len(fsz) > 1 else None,
        ssd_mm=number(first.get("SSD")),
        wedge_angle=wedge if wedge else None,
        detector_type={"ION": "ION_CHAMBER", "SEM": "SEMICONDUCTOR"}.get(first.get("FLD", "").upper()),
        measured=measured,
        raw=raw,
        **line.meta(),
    )
    mode = first.get("MOD", "").upper()
    if mode and mode not in ("RAT", "ABS"):
        warnings.append(f"measurement mode {mode}")
    npts = number(first.get("PTS"))
    if npts is not None and int(npts) != len(points):
        warnings.append(f"%PTS says {int(npts)} points but {len(points)} were found")
    return Scan(curve=line.curve, positions=line.positions, values=dose, meta=meta, source=source, index=number_,
                warnings=warnings), []


def parse_omnipro(text: str, source: str = "") -> FileRead:
    lines = text.splitlines()
    if not any(line.lstrip().startswith((":MSR", "%VNR", ":SYS")) for line in lines[:50]):
        raise ValueError("not an RFA-300 ASCII (BDS) file")
    scans: list[Scan] = []
    warnings: list[str] = []
    codes: dict[str, list[str]] = {}
    points: list[list[float]] = []
    comments: list[str] = []
    declared: int | None = None
    count = 0

    def flush() -> None:
        nonlocal codes, points, comments, count
        if codes or points:
            count += 1
            scan, problems = _block_to_scan(codes, points, comments, count, source)
            warnings.extend(problems)
            if scan is not None:
                scans.append(scan)
        codes, points, comments = {}, [], []

    for lineno, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        head = stripped[0]
        if head == ":":
            word = _strip_comment(stripped)[1:].split()
            if word and word[0] == "MSR" and len(word) > 1:
                declared = int(number(word[1]) or 0)
            elif word and word[0] == "EOM":
                flush()
            elif word and word[0] == "EOF":
                break
        elif head == "%":
            body = _strip_comment(stripped)[1:]
            codes[body[:3].upper()] = body[3:].split()
        elif head == "=":
            values = [number(tok) for tok in _strip_comment(stripped)[1:].split()]
            if None in values:
                warnings.append(f"line {lineno}: data point not understood, ignored")
            else:
                points.append(values)
        elif head == "!":
            comments.append(stripped[1:].strip())
    flush()
    if declared is not None and declared != count:
        warnings.append(f":MSR declares {declared} curves but {count} were found")
    return FileRead(format="IBA RFA-300 ASCII (BDS)", scans=scans, warnings=warnings)
