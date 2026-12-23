"""Text exports of IBA OmniPro-Accept: the version 6 report, the version 7/8 table and the comma-separated table.

All three name the coordinate columns (Inline = in-plane, Crossline = cross-plane, Depth), so the scan line is taken
from the points and not from the name of the scan. Decimal commas are accepted. There is no public specification; the
layouts are those of public files written by several hospitals (docs/VALIDATION.md).

Version 7/8 (several curves may follow each other)::

    22/05/2021 11:05:56 a. m.
    Radiation device:  Clinac iX Accelerator
    Energy:  6 MeV                         (the unit gives the modality)
    Field detector:  Thimble
    SAD:  1000 mm
    SSD:  1000 mm
    Field size:  400 x 400 mm              (inline first)
    Scan type:  Beam
    Points [mm]:
    Inline  Crossline  Depth  Normalized field  Current field  Ratio
    0,0     0,0        79,3   49736,5           1585           0,7

"Ratio" is the field signal divided by the reference signal, normalised; it is empty when the scan has no reference, and
then "Normalized field" is used.

Version 6 (one curve)::

    Clinic:  ...                           (address lines, not kept)
    Radiation device   U02
    Energy   6 MV Photon
    SSD, SAD [cm]:  100  100
    Field size [cm x cm]:  40 x 40
    Field position inline (min, max) [cm]:  -20  20
    CurveType:  Inline Profile
    Points [cm]:  Inline  Crossline  Depth  Relative Dose
                  0.0     -25.0      5.0    9.2
"""

from __future__ import annotations

import csv
import re
from datetime import datetime

import numpy as np

from ..model import FileRead, Modality, Scan, ScanMeta
from .common import NotAScanLine, day_month_year, number, numbers, scan_line

PRIVATE = ("clinic", "address", "telephone", "email", "operator")  # not needed: never stored
MIN_RATIO_PCT = 10.0  # a smaller maximum means that "Ratio" was not filled in
_POINTS = re.compile(r"^\s*Points\s*\[\s*(cm|mm)\s*\]\s*:?\s*(.*)$", re.IGNORECASE)
_DATE_LINE = re.compile(r"^\s*\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\s+\d{1,2}:\d{2}")


def is_omnipro_text(text: str) -> bool:
    return any(_POINTS.match(ln) for ln in text.splitlines()) and "crossline" in text.lower()


def is_iba_csv(text: str) -> bool:
    return text.lstrip().lower().startswith("scancolor,scantype,")


# -- shared by the three layouts ---------------------------------------------------------------------------------
def _beam(text: str) -> tuple[Modality | None, float | None, bool | None]:
    upper = text.upper()
    modality = None
    if "ELE" in upper or "MEV" in upper:
        modality = Modality.ELECTRON
    elif "PHO" in upper or "MV" in upper:
        modality = Modality.PHOTON
    found = numbers(text)
    fff = True if modality is Modality.PHOTON and "FFF" in upper else None
    return modality, (found[0] if found else None), fff


def _scan(columns: list[str], rows: list[list[float]], unit: float, index: int, source: str,
          warnings: list[str], fields: dict) -> tuple[Scan | None, list[str]]:
    """One curve from a table with named columns; ``unit`` converts the coordinates to mm."""
    names = [c.strip().lower() for c in columns]
    where = {}
    for key, words in (("inplane", ("inline", "inplane")), ("crossplane", ("crossline", "crossplane")),
                       ("depth", ("depth",))):
        where[key] = next((i for i, n in enumerate(names) if n.startswith(words)), None)
    signals = [i for i, n in enumerate(names) if i not in where.values() and n]
    if None in where.values() or not signals:
        return None, [f"curve {index}: columns {', '.join(columns)} not understood; skipped"]
    data = np.asarray(rows, dtype=float)
    column = signals[0]
    ratio = next((i for i in signals if names[i].startswith("ratio")), None)
    if ratio is not None:
        filled = np.nanmax(data[:, ratio]) >= MIN_RATIO_PCT
        column = ratio if filled else next((i for i in signals if names[i].startswith("normalized")), column)
        if not filled:
            warnings.append("no field/reference ratio in the file: the field signal alone is used")
    try:
        line = scan_line(*(data[:, where[k]] * unit for k in ("inplane", "crossplane", "depth")))
    except NotAScanLine as e:
        return None, [f"curve {index}: {e}; skipped"]
    meta = ScanMeta(**fields, **line.meta())
    size = (meta.field_inplane_mm, meta.field_crossplane_mm)
    if None not in size and size[0] != size[1]:
        warnings.append(f"field size read as {size[0]:g} mm in-plane x {size[1]:g} mm cross-plane")
    return Scan(curve=line.curve, positions=line.positions, values=data[:, column], meta=meta, source=source,
                index=index, warnings=warnings + line.warnings), []


# -- versions 6, 7 and 8 -------------------------------------------------------------------------------------------
def _row(line: str) -> list[float] | None:
    values = [float("nan") if tok.lower() == "nan" else number(tok) for tok in line.split()]
    return None if len(values) < 4 or None in values else values


def _key(line: str) -> tuple[str, str]:
    """'Radiation device:\\tU02' or 'Energy\\t6 MV Photon' -> (lower-case key without its unit, value)."""
    head, sep, value = line.partition(":")
    if "\t" in head.strip():  # version 6 has lines without a colon, whose value may hold one: 'Gantry\t0 °(0°: up)'
        head, sep, value = line.strip().partition("\t")
    return re.sub(r"\s*[\[(].*$", "", head).strip().lower(), value.strip() if sep else ""


def _table(header: list[str], columns: list[str], rows: list[list[float]], unit: float, index: int,
           source: str) -> tuple[Scan | None, list[str]]:
    warnings: list[str] = []
    meta: dict[str, str] = {}
    units: dict[str, float] = {}
    date_text = None
    for ln in header:
        if _DATE_LINE.match(ln):
            date_text = ln.strip()
            continue
        key, value = _key(ln)
        if key and key not in meta and not key.startswith(PRIVATE):
            meta[key] = value
            units[key] = 10.0 if re.search(r"\[\s*cm|\bcm\b", ln) else 1.0

    def lengths(*keys: str) -> list[float]:
        key = next((k for k in keys if k in meta), None)
        return [] if key is None else [v * units[key] for v in numbers(meta[key])]

    modality, energy, fff = _beam(meta.get("radiation type and energy") or meta.get("energy", ""))
    if modality is Modality.PHOTON and "FFF" in meta.get("rate type", "").upper():
        fff = True
    ssd = sad = None
    if "ssd, sad" in meta or "sad, ssd" in meta:
        key = "ssd, sad" if "ssd, sad" in meta else "sad, ssd"
        pair = lengths(key)
        if len(pair) == 2:
            ssd, sad = pair if key == "ssd, sad" else reversed(pair)
    else:
        ssd, sad = ((lengths(k) or [None])[0] for k in ("ssd", "sad"))
    size = lengths("field size")
    fields = {"field_inplane_mm": size[0] if len(size) == 2 else None,
              "field_crossplane_mm": size[1] if len(size) == 2 else None}
    for axis, key in (("inplane", "field position inline"), ("crossplane", "field position crossline")):
        jaws = lengths(key)
        if len(jaws) == 2 and jaws[1] > jaws[0]:
            fields[f"field_{axis}_mm"] = jaws[1] - jaws[0]
            fields[f"collimator_offset_{axis}_mm"] = (jaws[0] + jaws[1]) / 2
    measured = None
    if "measurement time" in meta:
        try:
            measured = datetime.strptime(meta["measurement time"][:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            warnings.append(f"date {meta['measurement time'][:30]} not understood")
    elif date_text:
        measured, problem = day_month_year(date_text)
        warnings += [problem] if problem else []
    wedge = (numbers(meta.get("wedge", "")) or [None])[0]
    if wedge:
        warnings.append(f"wedged field ({wedge:g} deg): gamma only, no flatness/symmetry")
    quantity = meta.get("quantity", "")
    ionisation = modality is Modality.ELECTRON and "ioni" in quantity.lower()
    if quantity and not any(word in quantity.lower() for word in ("dose", "ioni")):
        warnings.append(f"the file holds '{quantity}', not dose")
    detector = meta.get("field detector") or meta.get("detector type", "")
    name, _, offset = detector.partition("Offset to P eff")
    shift = numbers(offset.partition("Radius")[0])
    epom = None
    if shift:
        epom = f"offset to P eff {shift[0] * (10.0 if '[cm]' in offset else 1.0):g} mm"
    angles = {k: (numbers(next((v for n, v in meta.items() if n.startswith(k)), "")) or [None])[0]
              for k in ("gantry", "collimator")}
    kind = meta.get("curvetype") or meta.get("scan type", "")
    machine = (meta.get("radiation device") or meta.get("rad device") or "").removesuffix(" Accelerator").strip()
    fields |= {"machine": machine or None, "modality": modality, "energy": energy, "fff": fff, "ssd_mm": ssd,
               "sad_mm": sad, "wedge_angle": wedge or None, "detector": " ".join(name.split()) or None,
               "detector_type": " ".join(name.split()).upper() or None, "epom": epom, "measured": measured,
               "ionisation": ionisation, "gantry_deg": angles["gantry"], "collimator_deg": angles["collimator"],
               "raw": meta}
    if any(len(r) != len(rows[0]) for r in rows):
        width = min(len(r) for r in rows)
        rows, columns = [r[:width] for r in rows], columns[:width]
    scan, problems = _scan(columns, rows, unit, index, source, warnings, fields)
    return scan, [p.replace(f"curve {index}:", f"curve {index} ({kind}):") if kind else p for p in problems]


def parse_omnipro_text(text: str, source: str = "") -> FileRead:
    """OmniPro-Accept 6 reports and 7/8 tables: header lines, a 'Points' line, column names, rows; repeated."""
    scans: list[Scan] = []
    warnings: list[str] = []
    header: list[str] = []
    columns: list[str] | None = None
    rows: list[list[float]] = []
    unit, count = 1.0, 0

    def flush() -> None:
        nonlocal header, columns, rows, count
        if columns is not None:
            count += 1
            if len(rows) < 2:
                warnings.append(f"curve {count}: no data points; skipped")
            else:
                scan, problems = _table(header, columns, rows, unit, count, source)
                warnings.extend(problems)
                if scan is not None:
                    scans.append(scan)
        header, columns, rows = [], None, []

    waiting = False  # the column names stand on the line after 'Points [mm]:'
    for ln in text.splitlines():
        if not ln.strip():
            continue
        points = _POINTS.match(ln)
        if points:
            if columns is not None:
                flush()
            unit = 10.0 if points[1].lower() == "cm" else 1.0
            columns = [c for c in points[2].split("\t") if c.strip()]
            waiting = not columns
        elif waiting:
            columns = [c for c in re.split(r"\t+|\s{2,}", ln.strip()) if c.strip()]
            waiting = False
        elif columns is not None:
            values = _row(ln)
            if values is None:
                flush()
                header.append(ln)
            else:
                rows.append(values)
        else:
            header.append(ln)
    flush()
    if not count:
        raise ValueError("not an OmniPro-Accept text export: no 'Points' table found")
    return FileRead(format="IBA OmniPro-Accept text", scans=scans, warnings=warnings)


# -- comma-separated table -------------------------------------------------------------------------------------------
def parse_iba_csv(text: str, source: str = "") -> FileRead:
    """One line of names (``ScanColor,ScanType,RadiationType,Energy,Medium,FieldSize``), then for every curve a line of
    values (``"Color [...]",Crossline,Photons,15,Water,"10, 10"``, field size in cm), the column names with their units
    (``,Crossline(cm),Inline(cm),Depth(cm),Dose(%)``) and the points. The SSD is not in the file."""
    scans: list[Scan] = []
    warnings: list[str] = []
    keys: list[str] = []
    blocks: list[tuple[dict[str, str], list[list[str]]]] = []
    for cells in csv.reader(text.splitlines()):
        cells = [c.strip() for c in cells]
        if [c.lower() for c in cells[:2]] == ["scancolor", "scantype"]:
            keys = [c.lower() for c in cells]
        elif cells and cells[0]:
            blocks.append((dict(zip(keys, cells, strict=False)), []))
        elif blocks and any(cells):
            blocks[-1][1].append(cells)
    for index, (info, lines) in enumerate(blocks, start=1):
        if len(lines) < 3:
            warnings.append(f"curve {index}: no data points; skipped")
            continue
        used = [i for i, c in enumerate(lines[0]) if c]
        columns = [lines[0][i] for i in used]
        table = [[number(r[i]) if i < len(r) else None for i in used] for r in lines[1:]]
        rows = [r for r in table if None not in r]
        notes = [f"{len(table) - len(rows)} lines not understood, ignored"] if len(rows) < len(table) else []
        if len(rows) < 2:
            warnings.append(f"curve {index}: no data points; skipped")
            continue
        unit = 10.0 if "(cm)" in " ".join(columns).lower() else 1.0
        kind = info.get("radiationtype", "").upper()
        modality = Modality.PHOTON if kind.startswith("PHO") else Modality.ELECTRON if kind.startswith("ELE") else None
        size = [10.0 * v for v in numbers(info.get("fieldsize", ""))]
        notes.append("the SSD is not in the file: enter it before comparing")
        fields = {"modality": modality, "energy": number(info.get("energy")),
                  "fff": True if modality is Modality.PHOTON and "FFF" in " ".join(info.values()).upper() else None,
                  "field_inplane_mm": size[0] if len(size) == 2 else None,
                  "field_crossplane_mm": size[1] if len(size) == 2 else None, "raw": info}
        scan, problems = _scan(columns, rows, unit, index, source, notes, fields)
        warnings.extend(problems)
        if scan is not None:
            scans.append(scan)
    return FileRead(format="IBA scan table (CSV)", scans=scans, warnings=warnings)
