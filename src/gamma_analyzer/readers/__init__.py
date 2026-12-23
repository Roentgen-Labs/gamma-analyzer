"""File readers. Use :func:`read_file`; the format is recognised from the content."""

from .detect import decode, read_file, read_text, sniff
from .mcc import parse_mcc
from .omnipro import parse_omnipro
from .omnipro_text import parse_iba_csv, parse_omnipro_text
from .snc import parse_snc
from .text import parse_text
from .w2cad import parse_w2cad

__all__ = ["decode", "read_file", "read_text", "sniff", "parse_iba_csv", "parse_mcc", "parse_omnipro",
           "parse_omnipro_text", "parse_snc", "parse_text", "parse_w2cad"]
