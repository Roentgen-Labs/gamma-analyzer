"""Generic text / CSV: one table with a position column and one or more signal columns.

Delimiter (comma, semicolon, tab or spaces) and decimal comma are detected. Lines before the first row of numbers are
the header. When the header names at least two coordinate columns (Inline/Crossline/Depth or X/Y/Z), the scan line is
taken from them; otherwise the first column holds the positions, constant columns are ignored, and every other column
is a curve. A header mentioning "cm" (e.g. ``Position (cm)``) switches the positions to centimetres.

The file says nothing about the set-up, so the curve type is guessed (profile if the positions run through zero,
otherwise depth dose) unless the column name or the user gives it, and every scan carries a warning to check the set-up.
Files that are not one such table are refused, because a table read the wrong way still gives numbers.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from ..model import Curve, FileRead, Scan, ScanMeta
from .common import NotAScanLine, scan_line

MIN_ROWS = 5
MAX_COLUMNS = 40
SHORT_SCAN_MM = 60.0  # positions without a unit that span less than this may well be centimetres
SETUP_WARNING = "set-up (energy, field size, depth, SSD, FFF) not in the file: enter it before comparing"

_SPLIT = {",": re.compile(r"\s*,\s*"), ";": re.compile(r"\s*;\s*"), "\t": re.compile(r"\s*\t\s*"),
          " ": re.compile(r"\s+")}
_COORDINATES = {"inplane": ("inline", "inplane", "in-plane", "in plane"),
                "crossplane": ("crossline", "crossplane", "cross-plane", "cross plane"), "depth": ("depth",)}
_XYZ = {"x": "crossplane", "y": "inplane", "z": "depth"}


def _try_numbers(tokens: list[str], decimal_comma: bool) -> list[float] | None:
    out = []
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        if decimal_comma:
            tok = tok.replace(",", ".")
        try:
            out.append(float(tok))
        except ValueError:
            return None
    return out


def _detect(lines: list[str]) -> tuple[str, bool]:
    sample = [ln for ln in lines if ln.strip()][:200]
    best, best_score = " ", -1
    for delim in ("\t", ";", ",", " "):
        rows = 0
        for ln in sample:
            parts = _SPLIT[delim].split(ln.strip())
            if len(parts) >= 2 and _try_numbers(parts, decimal_comma=(delim != ",")) is not None:
                rows += 1
        if rows > best_score:
            best, best_score = delim, rows
    decimal_comma = best != "," and any(re.search(r"\d,\d", ln) for ln in sample)
    return best, decimal_comma


def _coordinate(name: str) -> str | None:
    bare = re.sub(r"[\[(].*$", "", name).strip().lower()
    if bare in _XYZ:
        return _XYZ[bare]
    return next((key for key, words in _COORDINATES.items() if bare.startswith(words)), None)


def _direction(x: np.ndarray) -> int:
    """+1 / -1 when the values (nearly) always rise / fall, 0 otherwise."""
    steps = np.diff(x)
    moving = steps[steps != 0]
    if moving.size == 0:
        return 0
    rising = float(np.mean(moving > 0))
    return 1 if rising >= 0.95 else -1 if rising <= 0.05 else 0


def _tables(lines: list[str], delim: str, decimal_comma: bool) -> tuple[list[str], list[list[list[float]]]]:
    """(header lines before the first number, tables separated by text lines)."""
    header: list[str] = []
    tables: list[list[list[float]]] = []
    fresh = True
    for ln in lines:
        if not ln.strip():
            continue
        nums = _try_numbers(_SPLIT[delim].split(ln.strip()), decimal_comma)
        if nums is None or len(nums) < 2:
            if not tables:
                header.append(ln.strip())
            fresh = True
            continue
        if fresh:
            tables.append([])
            fresh = False
        tables[-1].append(nums)
    merged: list[list[list[float]]] = []
    for table in tables:  # a comment inside a table does not end it: the positions go on in the same direction
        if merged and len(merged[-1][0]) == len(table[0]):
            joined = np.asarray([r[0] for r in merged[-1] + table])
            if _direction(joined) and np.sign(joined[len(merged[-1])] - joined[len(merged[-1]) - 1]) == _direction(joined):
                merged[-1] += table
                continue
        merged.append(table)
    return header, merged


def parse_text(text: str, source: str = "", curve: Curve | None = None, position_unit: str | None = None) -> FileRead:
    lines = text.splitlines()
    delim, decimal_comma = _detect(lines)
    header, tables = _tables(lines, delim, decimal_comma)
    usable = [t for t in tables if len(t) >= MIN_ROWS]
    if not usable:
        raise ValueError(f"fewer than {MIN_ROWS} numeric rows: not a usable profile or depth-dose file")
    if len(usable) > 1:
        raise ValueError(f"the file holds {len(usable)} separate tables: save one table per file, with the positions in the "
                         "first column (or use the scanner software's own export format)")
    rows = usable[0]
    width = Counter(len(r) for r in rows).most_common(1)[0][0]
    file_warnings: list[str] = []
    labels = rows[0] if len(rows[0]) == width - 1 > 1 else None  # a line of numbers over the signal columns
    if labels is not None:
        rows = rows[1:]
        common = min(len(labels), len(rows))
        if common >= 3 and labels[:common] == [r[0] for r in rows[:common]]:
            raise ValueError("the first column repeats the values of the first line: this is a table of output factors or "
                             "a similar matrix, not a scan")
    odd = sum(len(r) != width for r in rows)
    if odd:
        file_warnings.append(f"{odd} lines with another number of columns ignored")
    if width > MAX_COLUMNS:
        raise ValueError(f"a table with {width} columns is not a list of curves: the first column must hold the positions and "
                         "every other column one curve")
    data = np.asarray([r for r in rows if len(r) == width], dtype=float)
    names = [c for c in _SPLIT[delim].split(header[-1]) if c] if header else []
    if len(names) != width:
        names = ["", *(f"{v:g}" for v in labels)] if labels is not None else []

    warnings: list[str] = []
    unit = position_unit
    if unit is None:
        for head in (header[-1:], header):
            found = " ".join(head).lower()
            if re.search(r"[\(\[]\s*cm\s*[\)\]]|\bcm\b", found):
                unit = "cm"
            elif re.search(r"[\(\[]\s*mm\s*[\)\]]|\bmm\b", found):
                unit = "mm"
            if unit:
                break
    stated = unit is not None
    scale = 10.0 if unit == "cm" else 1.0

    coordinates = {}
    for i, name in enumerate(names):
        key = _coordinate(name)
        if key and key not in coordinates:
            coordinates[key] = i
    extra: dict = {}
    if len(coordinates) >= 2 and len(coordinates) < width:
        zero = np.zeros(len(data))
        try:
            line = scan_line(*(data[:, coordinates[k]] * scale if k in coordinates else zero
                               for k in ("inplane", "crossplane", "depth")))
        except NotAScanLine as e:
            raise ValueError(str(e)) from e
        positions, found_curve, warnings = line.positions, line.curve, list(line.warnings)
        if any(re.fullmatch(r"[xyz]", re.sub(r"[\[(].*$", "", n).strip().lower()) for n in names):
            warnings.append("columns read as X = cross-plane, Y = in-plane, Z = depth: check them")
        signals = [i for i in range(width) if i not in coordinates.values()]
        extra = {k: v for k, v in line.meta().items() if k != "depth_mm" or "depth" in coordinates}
    else:
        positions = data[:, 0] * scale
        if not _direction(positions):
            raise ValueError("the first column does not hold positions (its values do not rise or fall steadily): put the "
                             "positions in the first column and one curve in every other column")
        found_curve = None
        if len(coordinates) == 1 and names and _coordinate(names[0]) and names[0].strip().lower()[:1] not in ("x", "y"):
            found_curve = {"inplane": Curve.INPLANE, "crossplane": Curve.CROSSPLANE, "depth": Curve.PDD}[
                next(iter(coordinates))]
        signals = [i for i in range(1, width) if np.ptp(data[:, i]) > 0]
        if len(signals) < width - 1:
            file_warnings.append(f"{width - 1 - len(signals)} columns with one constant value ignored")
        if not signals:
            raise ValueError("no curve in the file: every column after the first is constant")
    if not stated:
        warnings.append("position unit not stated in the file: millimetres assumed")
        reach = float(np.max(np.abs(positions)))
        if reach < SHORT_SCAN_MM:
            warnings.append(f"the positions only reach {reach:g} mm: if they are in centimetres, choose cm as the unit")
    if curve is None:
        curve = found_curve
    if curve is None:
        span_neg, span_pos = -positions.min(), positions.max()
        curve = Curve.PROFILE if (span_neg > 5.0 and span_pos > 5.0) else Curve.PDD
        warnings.append(f"curve type not stated in the file: guessed '{curve.label}'")
    scans = []
    for number_, col in enumerate(signals, start=1):
        meta = ScanMeta(raw={"column": names[col] if names else str(col)}, **extra)
        scans.append(Scan(curve=curve, positions=positions, values=data[:, col], meta=meta, source=source,
                          index=number_, warnings=warnings + [SETUP_WARNING]))
    return FileRead(format="text/CSV", scans=scans, warnings=file_warnings)
