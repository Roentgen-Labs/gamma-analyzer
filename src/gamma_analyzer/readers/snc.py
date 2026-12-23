"""Sun Nuclear 3D SCANNER text export (``.snctxt``, "Tab-Delimited Scan Output")::

    BEGIN SCAN
    Summary Beam Type  Photon
    Summary Energy (MV/MeV)  6.00
    Summary FieldSize X (cm)  40.00
    ...
    BEGIN DOSE TABLE
    Action  Initial Scan
      X (cm)  Y (cm)  Z (cm)  Relative Dose (%)
      -25.971 -0.014  5       4.71918616758957
    END DOSE TABLE
    ...  (set-up keys, raw data)
    END SCAN

X = crossline (cross-plane), Y = inline (in-plane), Z = depth. When a scan has several dose tables (one per processing
step) the last one is used.
"""

from __future__ import annotations

import re

import numpy as np

from ..model import FileRead, Modality, Scan, ScanMeta
from .common import NotAScanLine, day_month_year, number, scan_line


def is_snc_scan(text: str) -> bool:
    return "BEGIN DOSE TABLE" in text and "BEGIN SCAN" in text


def _length(meta: dict[str, str], *names: str) -> float | None:
    """A length in mm from the first of ``names`` that is in the file; the unit stands in the key."""
    for name in names:
        for key, value in meta.items():
            if key.lower().startswith(name) and number(value) is not None:
                return number(value) * (10.0 if "(cm)" in key else 1.0)
    return None


def _scan(meta: dict[str, str], tables: list[tuple[str, list[str], list[list[float]]]], index: int,
          source: str) -> tuple[Scan | None, list[str]]:
    if not tables or len(tables[-1][2]) < 2:
        return None, [f"scan {index}: no dose table; skipped"]
    action, columns, rows = tables[-1]
    names = [c.strip().upper()[:1] for c in columns]
    if names[:3] != ["X", "Y", "Z"] or len(columns) < 4:
        return None, [f"scan {index}: columns {', '.join(columns)} not understood; skipped"]
    data = np.asarray([r[:4] for r in rows], dtype=float)
    unit = 10.0 if "(cm)" in columns[0].lower() else 1.0
    try:
        line = scan_line(inplane=data[:, 1] * unit, crossplane=data[:, 0] * unit, depth=data[:, 2] * unit)
    except NotAScanLine as e:
        return None, [f"scan {index}: {e}; skipped"]
    warnings = list(line.warnings)
    if len(tables) > 1:
        warnings.append(f"{len(tables)} dose tables in the file (processing steps): the last one, '{action}', is used")
    beam = (meta.get("Beam Type") or meta.get("Summary Beam Type", "")).upper()
    modality = Modality.PHOTON if beam.startswith("PHO") else Modality.ELECTRON if beam.startswith("ELE") else None
    energy_text = next((v for k, v in meta.items() if k.startswith(("Summary Energy", "Energy"))), "")
    fff = True if modality is Modality.PHOTON and "FFF" in f"{beam} {energy_text}".upper() else None
    wedge = next((number(v) for k, v in meta.items() if "Wedge Angle" in k), None)
    if wedge:
        warnings.append(f"wedged field ({wedge:g} deg): gamma only, no flatness/symmetry")
    measured = None
    if meta.get("Scan Date"):
        measured, problem = day_month_year(meta["Scan Date"])
        warnings += [problem] if problem else []
    epom = _length(meta, "effective point of measurement")
    fields = {
        "machine": meta.get("Delivery System") or None,
        "modality": modality,
        "energy": number(re.sub(r"[^0-9.,]", "", energy_text)),
        "fff": fff,
        "field_inplane_mm": _length(meta, "field size y", "summary fieldsize y"),
        "field_crossplane_mm": _length(meta, "field size x", "summary fieldsize x"),
        "ssd_mm": _length(meta, "source to surface distance"),
        "wedge_angle": wedge or None,
        "detector": meta.get("Field Detector Model #") or None,
        "epom": None if epom is None else f"effective point of measurement {epom:g} mm",
        "measured": measured,
        "gantry_deg": next((number(v) for k, v in meta.items() if k.startswith("Gantry Angle")), None),
        "collimator_deg": next((number(v) for k, v in meta.items() if k.startswith("Collimator Angle")), None),
        "raw": {k: v for k, v in meta.items() if k not in ("Institution", "Operator") and v},
    }
    return Scan(curve=line.curve, positions=line.positions, values=data[:, 3], meta=ScanMeta(**fields, **line.meta()),
                source=source, index=index, warnings=warnings), []


def parse_snc(text: str, source: str = "") -> FileRead:
    if not is_snc_scan(text):
        raise ValueError("not a Sun Nuclear scan export: no dose table found")
    scans: list[Scan] = []
    warnings: list[str] = []
    meta: dict[str, str] = {}
    tables: list[tuple[str, list[str], list[list[float]]]] = []
    where, count = "", 0
    for ln in text.splitlines():
        word = ln.strip()
        if word in ("BEGIN SCAN", "BEGIN DOSE TABLE", "BEGIN RAW DATA"):
            where = word
            if word == "BEGIN SCAN":
                meta, tables = {}, []
            elif word == "BEGIN DOSE TABLE":
                tables.append(("", [], []))
        elif word in ("END DOSE TABLE", "END RAW DATA"):
            where = "BEGIN SCAN"
        elif word == "END SCAN":
            count += 1
            scan, problems = _scan(meta, tables, count, source)
            warnings.extend(problems)
            if scan is not None:
                scans.append(scan)
            where = ""
        elif where == "BEGIN SCAN":
            key, _, value = ln.partition("\t")
            if key.strip():
                meta.setdefault(key.strip(), value.strip())
        elif where == "BEGIN DOSE TABLE" and word:
            cells = [c for c in ln.split("\t") if c.strip()]
            action, columns, rows = tables[-1]
            values = [number(c) for c in cells]
            if None not in values and len(values) >= 4:
                rows.append(values)
            elif cells[0].strip() == "Action":
                if rows:  # the next processing step in the same table
                    tables.append((" ".join(cells[1:]).strip(), [], []))
                else:
                    tables[-1] = (" ".join(cells[1:]).strip(), columns, rows)
            else:
                tables[-1] = (action, cells, rows)
    return FileRead(format="Sun Nuclear 3D SCANNER text", scans=scans, warnings=warnings)
