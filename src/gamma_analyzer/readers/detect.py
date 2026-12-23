"""Open any supported file: the format is recognised from its content, not its extension."""

from __future__ import annotations

import re
from pathlib import Path

from ..model import Curve, FileRead
from .mcc import parse_mcc
from .omnipro import parse_omnipro
from .omnipro_text import is_iba_csv, is_omnipro_text, parse_iba_csv, parse_omnipro_text
from .snc import is_snc_scan, parse_snc
from .text import parse_text
from .w2cad import parse_w2cad

EXPORT_HINT = "export the scan as text (PTW: mcc; IBA: RFA-300 ASCII or the text table; Sun Nuclear: snctxt; or CSV)"
_SIGNATURES = ((b"PK\x03\x04", "an Excel workbook or a zip archive: save the sheet as CSV"),
               (b"\xd0\xcf\x11\xe0", "an old Excel or Word file: save the sheet as CSV"),
               (b"%PDF", f"a PDF: {EXPORT_HINT}"), (b"\x89HDF", f"an HDF5 file: {EXPORT_HINT}"))
_PARSERS = {"mcc": parse_mcc, "omnipro": parse_omnipro, "w2cad": parse_w2cad, "omnipro-text": parse_omnipro_text,
            "iba-csv": parse_iba_csv, "snc": parse_snc}


def decode(data: bytes) -> str:
    """The text of a file; binary files are refused with a hint what to export instead."""
    for start, what in _SIGNATURES:
        if data.startswith(start):
            raise ValueError(f"this is {what}")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):  # "Unicode text" of Excel
        return data.decode("utf-16", errors="replace")
    if b"\x00" in data[:4096]:
        raise ValueError(f"this is a binary file: {EXPORT_HINT}")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def sniff(text: str) -> str:
    head = text[:20000]
    if "BEGIN_SCAN_DATA" in head:
        return "mcc"
    stripped = [ln.lstrip() for ln in head.splitlines()[:60]]
    if any(ln.startswith((":MSR", ":SYS", "%VNR")) for ln in stripped):
        return "omnipro"
    if "$STOM" in head.upper():
        return "w2cad"
    if is_iba_csv(head):
        return "iba-csv"
    if is_snc_scan(text):
        return "snc"
    if is_omnipro_text(text):
        return "omnipro-text"
    return "text"


def unsupported(text: str) -> str | None:
    """Why a text file is not read, for known formats that the generic table reader would misread."""
    head = text[:3000]
    lines = [ln.strip().strip('"') for ln in head.splitlines()[:8]]
    if "MapCHECK" in head:
        return "a MapCHECK measurement is a detector map, not a scan: export single profiles as position and dose"
    if any(re.fullmatch(r"[XYZ]{3}", ln) for ln in lines) and any(re.fullmatch(r"\d\d-[A-Z]{3}-\d\d(\d\d)?", ln) for ln in lines):
        return "WMS/RFAplus tables (.wtx, .wda) are not supported: export the scan as RFA-300 ASCII or as text"
    if re.search(r"output\s+factor", head, re.IGNORECASE):
        return "a table of output factors is not a scan"
    return None


def read_text(text: str, source: str = "", curve: Curve | None = None, position_unit: str | None = None) -> FileRead:
    kind = sniff(text)
    if kind in _PARSERS:
        return _PARSERS[kind](text, source)
    reason = unsupported(text)
    if reason:
        raise ValueError(reason)
    return parse_text(text, source, curve=curve, position_unit=position_unit)


def read_file(path: str | Path, curve: Curve | None = None, position_unit: str | None = None) -> FileRead:
    """Read every scan in a file. ``curve`` and ``position_unit`` only apply to plain text/CSV files."""
    p = Path(path)
    return read_text(decode(p.read_bytes()), source=p.name, curve=curve, position_unit=position_unit)
